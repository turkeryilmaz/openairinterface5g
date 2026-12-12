/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*!
 * \brief Routines for UE MAC-layer power control procedures
 */

#include "LAYER2/NR_MAC_UE/mac_proto.h"
#include "executables/agc_options.h"
#include "radio/COMMON/radio_gain_device.h"
#include "common/utils/LOG/flight_recorder.h"

#define DEFAULT_P0_NOMINAL_PUCCH_0_DBM 0
#define DEFAULT_DELTA_F_PUCCH_0_DB 0
#define PUCCH_POWER_UNSUPPORTED INT16_MIN

// TODO: This should be part of mac instance
/* TS 38.213 9.2.5.2 UE procedure for multiplexing HARQ-ACK/SR and CSI in a PUCCH */
/* this is a counter of number of pucch format 4 per subframe */
static int nb_pucch_format_4_in_subframes[NR_NUMBER_OF_SUBFRAMES_PER_FRAME] = {0};

bool nr_ue_get_effective_tx_power_bounds(int standard_min, int standard_max, int *minimum, int *maximum)
{
  if (!minimum || !maximum)
    return false;

  if (!radio_gain_device_tx_relative_actuating()) {
    *minimum = standard_min;
    *maximum = standard_max;
    return true;
  }

  int digital_min;
  int digital_max;
  if (standard_min > standard_max || !radio_gain_device_relative_tx_bounds(&digital_min, &digital_max) || digital_min > digital_max)
    return false;

  *minimum = max(standard_min, digital_min);
  *maximum = min(standard_max, digital_max);
  return *minimum <= *maximum;
}

/* Share PRACH's retained clipping correction without folding it into a TPC state.
 * A valid raw reference is an int target plus the available nonnegative int16_t pathloss. */
static bool get_relative_tx_correction(const NR_UE_MAC_INST_t *mac, int64_t *correction)
{
  const RA_config_t *ra = &mac->ra;
  if (!ra->relative_prach_reference_valid || ra->relative_prach_first_request < INT_MIN
      || ra->relative_prach_first_request > (int64_t)INT_MAX + INT16_MAX)
    return false;
  *correction = (int64_t)ra->relative_prach_first_selected - ra->relative_prach_first_request;
  return true;
}

static bool checked_tx_adjustment(double value, int *adjustment)
{
  if (!isfinite(value) || value < INT_MIN || value > INT_MAX)
    return false;
  *adjustment = value;
  return true;
}

static double relative_ra_ramp(const NR_PRACH_RESOURCES_t *prach)
{
  return prach->preamble_power_ramping_cnt > 0
             ? (double)(prach->preamble_power_ramping_cnt - 1) * prach->preamble_power_ramping_step
             : 0;
}

/* Preserve the raw formula's integer truncation before translating its origin.
 * INT_MIN remains the unavailable-request sentinel used by deferred PUSCH. */
static bool relative_tx_request(double raw_request, int64_t correction, int64_t *raw, int *translated)
{
  if (!isfinite(raw_request) || raw_request < -0x1p63 || raw_request >= 0x1p63)
    return false;
  *raw = raw_request;
  if (*raw <= (int64_t)INT_MIN - correction || *raw > (int64_t)INT_MAX - correction)
    return false;
  *translated = *raw + correction;
  return true;
}

static void record_relative_tx_power(const NR_UE_MAC_INST_t *mac,
                                     unsigned channel,
                                     int64_t raw,
                                     int64_t correction,
                                     int request,
                                     int minimum,
                                     int maximum,
                                     int selected)
{
  if (!flight_recorder_sample_power(FLIGHT_SAMPLE_UE_TX_RELATIVE_POWER,
                                    channel,
                                    mac->ue_id,
                                    correction,
                                    minimum,
                                    maximum,
                                    selected))
    return;
  flight_recorder_emit(FLIGHT_EVENT_UE_TX_RELATIVE_TRANSLATION, channel, raw, correction, request, minimum, maximum);
  flight_recorder_emit(FLIGHT_EVENT_UE_TX_RELATIVE_BOUNDS, channel, -1, minimum, maximum, request, selected);
}

/* TS 38.211 Table 6.4.1.3.3.2-1: DM-RS positions for PUCCH format 3 and 4 */
static const int nb_symbols_excluding_dmrs[11][2][2]
= {
/*                     No additional DMRS            Additional DMRS   */
/* PUCCH length      No hopping   hopping         No hopping   hopping */
/* index                  0          1                 0          1    */
/*    4     */    {{      3    ,     2   }   ,  {      3     ,    2    }},
/*    5     */    {{      3    ,     3   }   ,  {      3     ,    3    }},
/*    6     */    {{      4    ,     4   }   ,  {      4     ,    4    }},
/*    7     */    {{      5    ,     5   }   ,  {      5     ,    5    }},
/*    8     */    {{      6    ,     6   }   ,  {      6     ,    6    }},
/*    9     */    {{      7    ,     7   }   ,  {      7     ,    7    }},
/*   10     */    {{      8    ,     8   }   ,  {      6     ,    6    }},
/*   11     */    {{      9    ,     9   }   ,  {      7     ,    7    }},
/*   12     */    {{     10    ,    10   }   ,  {      8     ,    8    }},
/*   13     */    {{     11    ,    11   }   ,  {      9     ,    9    }},
/*   14     */    {{     12    ,    12   }   ,  {     10     ,   10    }},
};

// ∆MPR according to Table 6.2.2-3 38.101-1
static float get_delta_mpr(uint16_t nr_band, frame_type_t frame_type, int scs, int channel_bandwidth, int power_class)
{
  if (compare_relative_ul_channel_bw(nr_band, scs, channel_bandwidth, frame_type)) {
    if (power_class == 3) {
      if ((nr_band == 28 || nr_band == 83) && channel_bandwidth == 30) {
        return 0.5f;
      }
    }
    if (power_class == 3 || power_class == 2) {
      if ((nr_band == 40 || nr_band == 97) && channel_bandwidth == 100) {
        return 1.0f;
      }
    }
  }
  return 0;
}

// MPR according to 38-101 6.2.2
static float get_mpr(int Qm, int N_RB_UL, bool is_transform_precoding, int n_prbs, int start_prb, int power_class)
{
  float MPR = 0;
  int rb_low = (n_prbs / 2) > 1 ? (n_prbs / 2) : 1;
  int rb_high = N_RB_UL - rb_low - n_prbs;
  bool is_inner_rb = start_prb >= rb_low && start_prb <= rb_high && n_prbs <= ((N_RB_UL / 2) + (N_RB_UL & 1));
  switch (power_class) {
    case 3:
      // Table 6.2.2-1 in 38.101
      switch (Qm) {
        case 1:
          AssertFatal(false, "MPR for Pi/2 BPSK not implemented yet\n");
          break;
        case 2:
          if (is_transform_precoding) {
            if (!is_inner_rb)
              MPR = 1;
          } else {
            if (is_inner_rb)
              MPR = 1.5;
            else
              MPR = 3;
          }
          break;
        case 4:
          if (is_transform_precoding) {
            if (is_inner_rb)
              MPR = 1;
            else
              MPR = 2;
          } else {
            if (is_inner_rb)
              MPR = 2;
            else
              MPR = 3;
          }
          break;
        case 6:
          if (is_transform_precoding)
            MPR = 2.5;
          else
            MPR = 3.5;
          break;
        case 8:
          if (is_transform_precoding)
            MPR = 4.5;
          else
            MPR = 6.5;
          break;
          break;
        default:
          AssertFatal(false, "Invalid Qm %d\n", Qm);
      }
      break;
    default:
      AssertFatal(false, "PowerClass != 3 not implemented\n");
  }
  return MPR;
}

// Implementation of 6.2.4 Configured ransmitted power
// 3GPP TS 38.101-1 version 16.5.0 Release 16
// -
// The UE is allowed to set its configured maximum output power PCMAX,f,c for carrier f of serving cell c in each slot.
// The configured maximum output power PCMAX,f,c is set within the following bounds: PCMAX_L,f,c <=  PCMAX,f,c <=  PCMAX_H,f,c
// -
// Measurement units:
// - p_max:              dBm
// - delta_TC_c:         dB
// - P_powerclass:       dBm
// - delta_P_powerclass: dB
// - MPR_c:              dB
// - delta_MPR_c:        dB
// - delta_T_IB_c        dB
// - delta_rx_SRS        dB
// note:
// - Assuming:
// -- Powerclass 3 capable UE (which is default power class unless otherwise stated)
// -- Maximum power reduction (MPR_c) for power class 3
// -- no additional MPR (A_MPR_c)
float nr_get_Pcmax(int p_Max,
                   uint16_t nr_band,
                   frame_type_t frame_type,
                   frequency_range_t frequency_range,
                   int channel_bandwidth,
                   int Qm,
                   bool powerBoostPi2BPSK,
                   int scs,
                   int N_RB_UL,
                   bool is_transform_precoding,
                   int n_prbs,
                   int start_prb)
{
  const int power_class = 3; // Assume power class 3
  if (frequency_range == FR1) {
    int p_powerclass = 23; // dBm assuming poweclass 3 UE
    const bool has_p_max = p_Max != INT_MIN;
    int p_emax = has_p_max ? p_Max : p_powerclass;
    int delta_P_powerclass = 0; // for powerclass 2 needs to be changed
    if (Qm == 1 && powerBoostPi2BPSK && (nr_band == 40 || nr_band == 41 || nr_band == 77 || nr_band == 78 || nr_band == 79)) {
      if (has_p_max && p_emax >= 20)
        p_emax += 3;
      delta_P_powerclass -= 3;
    }

    // TODO to be set for CA and DC
    int delta_T_IB = 0;

    // TODO in case of band 41 and PRB allocation within 4MHz of the upper or lower limit of the band -> delta_TC = 1.5
    if (nr_band == 41)
      LOG_E(NR_MAC, "Need to implement delta_TC for band 41\n");
    int delta_TC = 0;

    float MPR = get_mpr(Qm, N_RB_UL, is_transform_precoding, n_prbs, start_prb, power_class);
    float delta_MPR = get_delta_mpr(nr_band, frame_type, scs, channel_bandwidth, power_class);
    int A_MPR = 0; // TODO too complicated to implement for now (see 6.2.3 in 38.101-1)
    int delta_rx_SRS = 0; // TODO for SRS
    int P_MPR = 0; // to ensure compliance with applicable electromagnetic energy absorption requirements

    float total_reduction = max(max(MPR + delta_MPR, A_MPR) + delta_T_IB + delta_TC + delta_rx_SRS, P_MPR);

    float pcmax_high, pcmax_low;
    if (has_p_max) {
      pcmax_high = p_emax < (p_powerclass - delta_P_powerclass) ? p_emax : (p_powerclass - delta_P_powerclass);
      pcmax_low = (p_emax - delta_TC) < (p_powerclass - delta_P_powerclass - total_reduction)
                      ? (p_emax - delta_TC)
                      : (p_powerclass - delta_P_powerclass - total_reduction);
    } else {
      pcmax_high = p_powerclass - delta_P_powerclass;
      pcmax_low = p_powerclass - delta_P_powerclass - total_reduction;
    }
    // TODO we need a strategy to select a value between minimum and maximum allowed PC_max
    float pcmax = (pcmax_low + pcmax_high) / 2;
    LOG_D(MAC,
          "Configured maximum output power:  %f dBm <= PCMAX %f dBm <= %f dBm MPR=%.2f deltaMPR=%.2f\n",
          pcmax_low,
          pcmax,
          pcmax_high,
          MPR,
          delta_MPR);
    return pcmax;
  } else {
    // FR2 TODO it is even more complex because it is radiated power
    return 23;
  }
}

float nr_get_Pcmin(int bandwidth_index) {
  const float table_38101_6_3_1_1[] = {
    -40, -40, -40, -40, -39, -38.2, -37.5, -37, -36.5, -36, -35.2, -34.6, -34, -33.5, -33
  };
  return table_38101_6_3_1_1[bandwidth_index];
}

// This is not entirely correct. In certain k2/k1/k0 settings we might postpone accumulating delta_PUCCH until next HARQ feedback
// slot. The correct way to do this would be to calculate the K_PUCCH (delta_PUCCH summation window end) for each PUCCH occasion and
// compare PUCCH transmission symbol with the reception symbol of the DCI containing delta_PUCCH to determine if the delta_PUCCH
// should be added at each occasion.
int get_sum_delta_pucch(NR_UE_MAC_INST_t *mac, int slot, frame_t frame)
{
  int delta_tpc_sum = 0;
  const int num_dl_harq = get_nrofHARQ_ProcessesForPDSCH(&mac->sc_info);

  for (int i = 0; i < num_dl_harq; i++) {
    for (int c = 0; c < 2; c++) {
      if (mac->dl_harq_info[i][c].active && mac->dl_harq_info[i][c].ul_slot == slot && mac->dl_harq_info[i][c].ul_frame == frame) {
        delta_tpc_sum += mac->dl_harq_info[i][c].delta_pucch;
        mac->dl_harq_info[i][c].delta_pucch = 0;
      }
    }
  }
  return delta_tpc_sum;
}

static int get_deltatf(uint16_t nb_of_prbs,
                       uint8_t N_symb_PUCCH,
                       uint8_t freq_hop_flag,
                       uint8_t add_dmrs_flag,
                       int N_sc_ctrl_RB,
                       int O_UCI)
{
  int DELTA_TF;
  int O_CRC = compute_pucch_crc_size(O_UCI);
  int N_symb = N_symb_PUCCH < 4 ? N_symb_PUCCH : nb_symbols_excluding_dmrs[N_symb_PUCCH - 4][add_dmrs_flag][freq_hop_flag];
  float N_RE = nb_of_prbs * N_sc_ctrl_RB * N_symb;
  float K1 = 6;
  if (O_UCI + O_CRC < 12)
    DELTA_TF = 10 * log10((double)(((K1 * (O_UCI)) / N_RE)));
  else {
    float K2 = 2.4;
    float BPRE = (O_UCI + O_CRC) / N_RE;
    DELTA_TF = 10 * log10((double)(pow(2, (K2 * BPRE)) - 1));
  }
  return DELTA_TF;
}

static bool select_single_pcell_pucch_power_control(const NR_UE_MAC_INST_t *mac,
                                                    const NR_PUCCH_Config_t *pucch_config,
                                                    const struct NR_PUCCH_PowerControl *power_config,
                                                    int16_t *p0_ue_pucch)
{
  if (!mac || !pucch_config || !power_config || !p0_ue_pucch || !power_config->p0_Set || !power_config->pathlossReferenceRSs
      || !pucch_config->spatialRelationInfoToAddModList || power_config->p0_Set->list.count != 1
      || power_config->p0_Set->list.array == NULL || power_config->p0_Set->list.array[0] == NULL
      || power_config->pathlossReferenceRSs->list.count != 1 || power_config->pathlossReferenceRSs->list.array == NULL
      || power_config->pathlossReferenceRSs->list.array[0] == NULL || pucch_config->spatialRelationInfoToAddModList->list.count != 1
      || pucch_config->spatialRelationInfoToAddModList->list.array == NULL
      || pucch_config->spatialRelationInfoToAddModList->list.array[0] == NULL) {
    LOG_D(MAC, "Unsupported dedicated PUCCH power control: require one P0, pathloss RS, and spatial relation\n");
    return false;
  }

  const NR_P0_PUCCH_t *p0 = power_config->p0_Set->list.array[0];
  const NR_PUCCH_PathlossReferenceRS_t *pathloss_reference = power_config->pathlossReferenceRSs->list.array[0];
  const NR_PUCCH_SpatialRelationInfo_t *spatial_relation = pucch_config->spatialRelationInfoToAddModList->list.array[0];
  if (spatial_relation->servingCellId != NULL
      || spatial_relation->closedLoopIndex != NR_PUCCH_SpatialRelationInfo__closedLoopIndex_i0
      || spatial_relation->p0_PUCCH_Id != p0->p0_PUCCH_Id
      || spatial_relation->pucch_PathlossReferenceRS_Id != pathloss_reference->pucch_PathlossReferenceRS_Id
      || spatial_relation->referenceSignal.present != NR_PUCCH_SpatialRelationInfo__referenceSignal_PR_ssb_Index
      || pathloss_reference->referenceSignal.present != NR_PUCCH_PathlossReferenceRS__referenceSignal_PR_ssb_Index
      || spatial_relation->referenceSignal.choice.ssb_Index != mac->mib_ssb
      || pathloss_reference->referenceSignal.choice.ssb_Index != mac->mib_ssb) {
    LOG_D(MAC, "Unsupported dedicated PUCCH power-control relation for active PCell SSB %d\n", mac->mib_ssb);
    return false;
  }

  *p0_ue_pucch = p0->p0_PUCCH_Value;
  return true;
}

// PUCCH Power control according to 38.213 section 7.2.1
int16_t get_pucch_tx_power_ue(NR_UE_MAC_INST_t *mac,
                              int scs,
                              NR_PUCCH_Config_t *pucch_Config,
                              int sum_delta_pucch,
                              uint8_t format_type,
                              uint16_t nb_of_prbs,
                              uint8_t freq_hop_flag,
                              uint8_t add_dmrs_flag,
                              uint8_t N_symb_PUCCH,
                              int subframe_number,
                              int O_uci,
                              uint16_t start_prb)
{
  NR_UE_UL_BWP_t *current_UL_BWP = mac->current_UL_BWP;
  AssertFatal(current_UL_BWP && current_UL_BWP->pucch_ConfigCommon,
              "Missing configuration: need UL_BWP and pucch_ConfigCommon to calculate PUCCH tx power\n");
  // p0_nominal is optional
  int16_t P_O_NOMINAL_PUCCH = DEFAULT_P0_NOMINAL_PUCCH_0_DBM;
  if (current_UL_BWP->pucch_ConfigCommon->p0_nominal != NULL) {
    P_O_NOMINAL_PUCCH = *current_UL_BWP->pucch_ConfigCommon->p0_nominal;
  }

  const struct NR_PUCCH_PowerControl *power_config = pucch_Config ? pucch_Config->pucch_PowerControl : NULL;
  const bool use_default_pucch_power_control = power_config == NULL || power_config->p0_Set == NULL;
  int16_t P_O_UE_PUCCH = 0;
  if (use_default_pucch_power_control) {
    if (pucch_Config && pucch_Config->spatialRelationInfoToAddModList != NULL) {
      LOG_D(MAC, "Unsupported PUCCH spatial relation without a dedicated P0 configuration\n");
      return PUCCH_POWER_UNSUPPORTED;
    }
  } else if (!select_single_pcell_pucch_power_control(mac, pucch_Config, power_config, &P_O_UE_PUCCH)) {
    return PUCCH_POWER_UNSUPPORTED;
  }

  int G_b_f_c = 0;

  int P_O_PUCCH = P_O_NOMINAL_PUCCH + P_O_UE_PUCCH;

  int16_t delta_F_PUCCH = DEFAULT_DELTA_F_PUCCH_0_DB;
  long *delta_F_PUCCH_config = NULL;
  int DELTA_TF;
  uint16_t N_ref_PUCCH;
  int N_sc_ctrl_RB = 0;

  /* computing of pucch transmission power adjustment */
  switch (format_type) {
    case 0:
      N_ref_PUCCH = 2;
      DELTA_TF = 10 * log10(N_ref_PUCCH / N_symb_PUCCH);
      delta_F_PUCCH_config = power_config ? power_config->deltaF_PUCCH_f0 : NULL;
      break;
    case 1:
      N_ref_PUCCH = 14;
      DELTA_TF = 10 * log10(N_ref_PUCCH / N_symb_PUCCH * O_uci);
      delta_F_PUCCH_config = power_config ? power_config->deltaF_PUCCH_f1 : NULL;
      break;
    case 2:
      N_sc_ctrl_RB = 10;
      DELTA_TF = get_deltatf(nb_of_prbs, N_symb_PUCCH, freq_hop_flag, add_dmrs_flag, N_sc_ctrl_RB, O_uci);
      delta_F_PUCCH_config = power_config ? power_config->deltaF_PUCCH_f2 : NULL;
      break;
    case 3:
      N_sc_ctrl_RB = 14;
      DELTA_TF = get_deltatf(nb_of_prbs, N_symb_PUCCH, freq_hop_flag, add_dmrs_flag, N_sc_ctrl_RB, O_uci);
      delta_F_PUCCH_config = power_config ? power_config->deltaF_PUCCH_f3 : NULL;
      break;
    case 4:
      N_sc_ctrl_RB = 14 / (nb_pucch_format_4_in_subframes[subframe_number]);
      DELTA_TF = get_deltatf(nb_of_prbs, N_symb_PUCCH, freq_hop_flag, add_dmrs_flag, N_sc_ctrl_RB, O_uci);
      delta_F_PUCCH_config = power_config ? power_config->deltaF_PUCCH_f4 : NULL;
      break;
    default: {
      LOG_E(MAC, "PUCCH unknown pucch format %d\n", format_type);
      return PUCCH_POWER_UNSUPPORTED;
    }
  }
  if (delta_F_PUCCH_config != NULL) {
    delta_F_PUCCH = *delta_F_PUCCH_config;
  }

  // 38.101-1: The allowed MPR for SRS, PUCCH formats 0, 1, 3 and 4, and PRACH shall be as specified for QPSK modulated DFT-
  // s-OFDM of equivalent RB allocation. The allowed MPR for PUCCH format 2 shall be as specified for QPSK
  // modulated CP-OFDM of equivalent RB allocation.
  int P_CMAX = nr_get_Pcmax(mac->p_Max,
                            mac->nr_band,
                            mac->frame_structure.frame_type,
                            mac->frequency_range,
                            current_UL_BWP->channel_bandwidth,
                            2,
                            false,
                            mac->current_UL_BWP->scs,
                            mac->current_UL_BWP->BWPSize,
                            format_type == 2,
                            1,
                            start_prb);
  int P_CMIN = current_UL_BWP->P_CMIN;
  const bool relative_tx = radio_gain_device_tx_relative_actuating();
  int64_t correction = 0;
  if (relative_tx
      && (!nr_ue_get_effective_tx_power_bounds(P_CMIN, P_CMAX, &P_CMIN, &P_CMAX) || !get_relative_tx_correction(mac, &correction)))
    return PUCCH_POWER_UNSUPPORTED;
  int16_t pathloss;
  if (!compute_nr_SSB_PL(mac, &pathloss))
    return PUCCH_POWER_UNSUPPORTED;

  if (power_config && power_config->twoPUCCH_PC_AdjustmentStates) {
    LOG_D(MAC, "PUCCH power control adjustment states with 2 states not yet implemented\n");
    return PUCCH_POWER_UNSUPPORTED;
  }
  int M_pucch_component = (10 * log10((double)(pow(2, scs) * nb_of_prbs)));

  const double raw_base = relative_tx ? (double)P_O_PUCCH + M_pucch_component + pathloss + delta_F_PUCCH + DELTA_TF
                                      : (int16_t)(P_O_PUCCH + M_pucch_component + pathloss + delta_F_PUCCH + DELTA_TF);
  const double pucch_power_without_g_pucch = raw_base + correction;

  if (!mac->pucch_power_control_initialized) {
    if (use_default_pucch_power_control) {
      // Initialize the PCell adjustment state from PRACH ramping and the RAR TPC command.
      NR_PRACH_RESOURCES_t *prach_res = &mac->ra.prach_resources;
      const double rampup_requested =
          relative_tx ? relative_ra_ramp(prach_res)
                      : (float)(prach_res->preamble_power_ramping_cnt > 0
                                    ? (prach_res->preamble_power_ramping_cnt - 1) * prach_res->preamble_power_ramping_step
                                    : 0);
      // The initial adjustment state bounds PRACH ramping before the per-occasion M_PUCCH term is applied.
      const double rampup_headroom = relative_tx
                                         ? P_CMAX - (raw_base - M_pucch_component + correction + mac->delta_msg2)
                                         : (float)(P_CMAX - (P_O_PUCCH + pathloss + delta_F_PUCCH + DELTA_TF + mac->delta_msg2));
      const double rampup = min(rampup_requested, max(0, rampup_headroom));
      if (relative_tx) {
        if (!checked_tx_adjustment(rampup + mac->delta_msg2, &G_b_f_c))
          return PUCCH_POWER_UNSUPPORTED;
      } else {
        G_b_f_c = (float)rampup + mac->delta_msg2;
      }
    } else {
      // A higher-layer P0 configuration resets the selected dedicated i0 state to zero.
      G_b_f_c = 0;
    }
  } else {
    G_b_f_c = mac->G_b_f_c;
  }

  // The caller supplies only TPC commands eligible for this PUCCH occasion.
  if (!((pucch_power_without_g_pucch + G_b_f_c >= P_CMAX && sum_delta_pucch > 0)
        || (pucch_power_without_g_pucch + G_b_f_c <= P_CMIN && sum_delta_pucch < 0))) {
    if (relative_tx) {
      if (!checked_tx_adjustment((double)G_b_f_c + sum_delta_pucch, &G_b_f_c))
        return PUCCH_POWER_UNSUPPORTED;
    } else {
      G_b_f_c += sum_delta_pucch;
    }
  }

  int pucch_power_requested;
  int64_t raw_request = 0;
  if (relative_tx) {
    if (!relative_tx_request(raw_base + G_b_f_c, correction, &raw_request, &pucch_power_requested))
      return PUCCH_POWER_UNSUPPORTED;
  } else {
    pucch_power_requested = (int)raw_base + G_b_f_c;
  }
  mac->pucch_power_control_initialized = true;
  mac->G_b_f_c = G_b_f_c;
  int pucch_power = relative_tx ? min(P_CMAX, max(P_CMIN, pucch_power_requested)) : min(P_CMAX, pucch_power_requested);
  if (relative_tx)
    record_relative_tx_power(mac,
                             FLIGHT_UE_TX_CHANNEL_PUCCH,
                             raw_request,
                             correction,
                             pucch_power_requested,
                             P_CMIN,
                             P_CMAX,
                             pucch_power);

  LOG_D(MAC,
        "PUCCH ( Tx power : %d dBm ) ( 10Log(...) : %d ) ( from Path Loss : %d ) ( delta_F_PUCCH : %d ) ( DELTA_TF : %d ) ( "
        "G_b_f_c : %d ) \n",
        pucch_power,
        M_pucch_component,
        pathloss,
        delta_F_PUCCH,
        DELTA_TF,
        G_b_f_c);

  return pucch_power;
}

// Returns the pathloss in dB for the active UL BWP on the selected carrier based on the DL RS associated with the PRACH transmission
// computation according to clause 7.4 (Physical random access channel) of 3GPP TS 38.213 version 16.3.0 Release 16
// Assumptions:
// - PRACH transmission from a UE is not in response to a detection of a PDCCH order by the UE
// Measurement units:
// - referenceSignalPower:   dBm/RE (average EPRE of the resources elements that carry secondary synchronization signals in dBm)
bool compute_nr_SSB_PL(const NR_UE_MAC_INST_t *mac, int16_t *pathloss)
{
  if (!mac || !pathloss || mac->mib_ssb >= MAX_NB_SSB)
    return false;

  const int rsrp_dBm = mac->ssb_measurements[mac->mib_ssb].ssb_rsrp_dBm;
  if (rsrp_dBm == INT_MIN)
    return false;

  const int64_t reference_signal_power_dBm = mac->phy_config.config_req.ssb_config.ss_pbch_power;
  const int64_t pathloss_dB = reference_signal_power_dBm - (int64_t)rsrp_dBm;
  // Keep develop's signed estimate on uncalibrated links. Managed TX requires nonnegative pathloss.
  if (pathloss_dB < INT16_MIN || pathloss_dB > INT16_MAX || (pathloss_dB < 0 && get_agc_options()->tx_actuation))
    return false;

  *pathloss = (int16_t)pathloss_dB;
  return true;
}

// PUSCH transmission power according to 38.213 7.1
static int get_pusch_tx_power_ue_core(NR_UE_MAC_INST_t *mac,
                                      int num_rb,
                                      int start_prb,
                                      uint16_t nb_symb_sch,
                                      uint16_t nb_dmrs_prb,
                                      uint16_t nb_ptrs_prb,
                                      uint16_t qm,
                                      uint16_t R,
                                      uint16_t beta_offset_csi1,
                                      uint32_t sum_bits_in_codeblocks,
                                      int delta_pusch,
                                      bool is_rar_tx_retx,
                                      bool transform_precoding,
                                      int *requested_power)
{
  if (requested_power)
    *requested_power = INT_MIN;
  LOG_D(NR_MAC,
        "PUSCH tx power determination num_rb=%d start_prb=%d nb_symb_sch=%u nb_dmrs_prb=%u nb_ptrs_prb=%u Qm=%u R= %u "
        "beta_offset_cs1=%u sum_bits_in_codeblocks=%u delta_pusch=%d is_rar_tx_retx=%d transform_precoding=%d\n",
        num_rb,
        start_prb,
        nb_symb_sch,
        nb_dmrs_prb,
        nb_ptrs_prb,
        qm,
        R,
        beta_offset_csi1,
        sum_bits_in_codeblocks,
        delta_pusch,
        is_rar_tx_retx,
        transform_precoding);
  NR_UE_UL_BWP_t *current_UL_BWP = mac->current_UL_BWP;
  AssertFatal(current_UL_BWP, "Missing configuration: need UL_BWP to calculate PUSCH tx power\n");
  const bool relative_tx = radio_gain_device_tx_relative_actuating();
  NR_PUSCH_Config_t *pusch_Config = current_UL_BWP->pusch_Config;
  bool has_pusch_config = pusch_Config != NULL;
  bool has_pusch_power_control_config = has_pusch_config && pusch_Config->pusch_PowerControl != NULL;
  bool is_provided_alpha_sets = has_pusch_power_control_config && pusch_Config->pusch_PowerControl->p0_AlphaSets != NULL;

  int P_O_NOMINAL_PUSCH;
  float alpha;
  const float alpha_factor_table[8] = {0.0f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f};
  if (is_rar_tx_retx || !is_provided_alpha_sets || current_UL_BWP->p0_NominalWithGrant == NULL) {
    int DELTA_PREAMBLE_MSG3 = 0;
    if (current_UL_BWP->msg3_DeltaPreamble) {
      DELTA_PREAMBLE_MSG3 = *current_UL_BWP->msg3_DeltaPreamble;
    }
    // Msg3's configured P0 excludes DELTA_PREAMBLE and the ramp added to f below (TS 38.213, 7.1.1).
    // Preserve the existing Type-2 non-RAR path, which also serves MsgA.
    const int P_O_PRE = mac->ra.ra_type == RA_2_STEP && !is_rar_tx_retx ? mac->ra.prach_resources.ra_preamble_rx_target_power
                                                                        : mac->ra.preambleReceivedTargetPower_config;
    if (relative_tx && ((int64_t)P_O_PRE + DELTA_PREAMBLE_MSG3 < INT_MIN || (int64_t)P_O_PRE + DELTA_PREAMBLE_MSG3 > INT_MAX))
      return INT_MIN;
    P_O_NOMINAL_PUSCH = P_O_PRE + DELTA_PREAMBLE_MSG3;

    if (has_pusch_power_control_config && pusch_Config->pusch_PowerControl->msg3_Alpha) {
      alpha = alpha_factor_table[*pusch_Config->pusch_PowerControl->msg3_Alpha];
    } else {
      alpha = 1.0f;
    }
  } else {
    P_O_NOMINAL_PUSCH = *current_UL_BWP->p0_NominalWithGrant;
    if (pusch_Config->pusch_PowerControl->p0_AlphaSets->list.array[0]->alpha) {
      alpha = alpha_factor_table[*pusch_Config->pusch_PowerControl->p0_AlphaSets->list.array[0]->alpha];
    } else {
      // Default according to 38.331 P0-PUSCH-AlphaSet field descriptions
      alpha = 1.0f;
    }
  }

  int P_O_UE_PUSCH;
  if (is_rar_tx_retx || !is_provided_alpha_sets) {
    P_O_UE_PUSCH = 0;
  } else {
    if (pusch_Config->pusch_PowerControl->p0_AlphaSets->list.array[0]->p0) {
      P_O_UE_PUSCH = *pusch_Config->pusch_PowerControl->p0_AlphaSets->list.array[0]->p0;
    } else {
      // Default according to 38.331 P0-PUSCH-AlphaSet field descriptions
      P_O_UE_PUSCH = 0;
    }
  }

  int mu = current_UL_BWP->scs;

  int M_pusch_component = 10 * log10((pow(2, mu)) * num_rb);
  int P_CMAX = nr_get_Pcmax(mac->p_Max,
                            mac->nr_band,
                            mac->frame_structure.frame_type,
                            mac->frequency_range,
                            mac->current_UL_BWP->channel_bandwidth,
                            qm,
                            false,
                            mac->current_UL_BWP->scs,
                            mac->current_UL_BWP->BWPSize,
                            transform_precoding,
                            num_rb,
                            start_prb);

  if (relative_tx && ((int64_t)P_O_NOMINAL_PUSCH + P_O_UE_PUSCH < INT_MIN || (int64_t)P_O_NOMINAL_PUSCH + P_O_UE_PUSCH > INT_MAX))
    return INT_MIN;
  int P_O_PUSCH = P_O_NOMINAL_PUSCH + P_O_UE_PUSCH;

  float DELTA_TF = 0;
  if (has_pusch_power_control_config && pusch_Config->pusch_PowerControl->deltaMCS) {
    float beta_offset = 1;
    float BPRE;
    if (sum_bits_in_codeblocks == 0) {
      float table_38_213_9_3_2[] = {
          1.125,   11.250,  21.375,  31.625,  41.750,  52.000,   62.250,   72.500,   82.875,   93.125,
          103.500, 114.000, 125.000, 136.250, 148.000, 1510.000, 1612.625, 1715.875, 1820.000,
      };
      beta_offset = table_38_213_9_3_2[beta_offset_csi1];
      BPRE = (qm * R / beta_offset) / 1024;
    } else {
      const int nb_subcarrier_per_rb = 12;
      const uint32_t N_RE = nb_subcarrier_per_rb * nb_symb_sch - nb_dmrs_prb - nb_ptrs_prb;
      BPRE = sum_bits_in_codeblocks / (float)(N_RE * num_rb);
    }
    DELTA_TF = 10 * log10(pow(2, BPRE * 1.25f) * beta_offset);
  }

  // TODO: compute pathloss using correct reference
  int16_t pathloss;
  if (!compute_nr_SSB_PL(mac, &pathloss))
    return INT_MIN;
  int P_CMIN = mac->current_UL_BWP->P_CMIN;
  int64_t correction = 0;
  if (relative_tx
      && (!nr_ue_get_effective_tx_power_bounds(P_CMIN, P_CMAX, &P_CMIN, &P_CMAX) || !get_relative_tx_correction(mac, &correction)))
    return INT_MIN;

  const double raw_base = relative_tx ? (double)P_O_PUSCH + M_pusch_component + alpha * pathloss + DELTA_TF
                                      : (float)(P_O_PUSCH + M_pusch_component + alpha * pathloss + DELTA_TF);
  const double pusch_power_without_f_b_f_c = raw_base + correction;

  int f_b_f_c = 0;
  const bool accumulate_tpc = !(has_pusch_power_control_config && pusch_Config->pusch_PowerControl->tpc_Accumulation);
  bool initialize_pusch = false;
  if (!accumulate_tpc) {
    f_b_f_c = delta_pusch;
  } else {
    if (!mac->pusch_power_control_initialized && is_rar_tx_retx) {
      NR_PRACH_RESOURCES_t *prach_res = &mac->ra.prach_resources;
      const double DELTA_P_rampup_requested =
          relative_tx ? relative_ra_ramp(prach_res)
                      : (float)((prach_res->preamble_power_ramping_cnt - 1) * prach_res->preamble_power_ramping_step);
      double DELTA_P_rampup = relative_tx
                                  ? P_CMAX - (pusch_power_without_f_b_f_c + delta_pusch)
                                  : (float)(P_CMAX - (P_O_PUSCH + M_pusch_component + alpha * pathloss + DELTA_TF + delta_pusch));
      DELTA_P_rampup = min(DELTA_P_rampup_requested, max(0, DELTA_P_rampup));
      if (relative_tx) {
        if (!checked_tx_adjustment(DELTA_P_rampup + delta_pusch, &f_b_f_c))
          return INT_MIN;
      } else {
        f_b_f_c = (float)DELTA_P_rampup + delta_pusch;
      }
      initialize_pusch = true;
    } else {
      f_b_f_c = mac->f_b_f_c;
      const double adjusted_power =
          relative_tx ? pusch_power_without_f_b_f_c + mac->f_b_f_c : (float)((float)pusch_power_without_f_b_f_c + mac->f_b_f_c);
      if (!((adjusted_power >= P_CMAX && delta_pusch > 0) || (adjusted_power <= P_CMIN && delta_pusch < 0))) {
        if (relative_tx) {
          if (!checked_tx_adjustment((double)f_b_f_c + delta_pusch, &f_b_f_c))
            return INT_MIN;
        } else {
          f_b_f_c += delta_pusch;
        }
      }
    }
  }
  LOG_D(NR_MAC,
        "PUSCH tx power components P_O_PUSCH=%d, M_pusch_component=%d, alpha*pathloss=%f, delta_TF=%f, f_b_f_c=%d\n",
        P_O_PUSCH,
        M_pusch_component,
        alpha * pathloss,
        DELTA_TF,
        f_b_f_c);
  int power_requested;
  int64_t raw_request = 0;
  if (relative_tx) {
    if (!relative_tx_request(raw_base + f_b_f_c, correction, &raw_request, &power_requested))
      return INT_MIN;
  } else {
    power_requested = P_O_PUSCH + M_pusch_component + alpha * pathloss + DELTA_TF + f_b_f_c;
  }
  if (accumulate_tpc) {
    mac->f_b_f_c = f_b_f_c;
    if (initialize_pusch) {
      mac->pusch_power_control_initialized = true;
      mac->delta_msg2 = delta_pusch;
    }
  }
  if (requested_power)
    *requested_power = power_requested;
  const int selected_power = relative_tx ? min(P_CMAX, max(P_CMIN, power_requested)) : min(P_CMAX, power_requested);
  if (relative_tx)
    record_relative_tx_power(mac,
                             FLIGHT_UE_TX_CHANNEL_PUSCH,
                             raw_request,
                             correction,
                             power_requested,
                             P_CMIN,
                             P_CMAX,
                             selected_power);
  return selected_power;
}

int get_pusch_tx_power_ue(NR_UE_MAC_INST_t *mac,
                          int num_rb,
                          int start_prb,
                          uint16_t nb_symb_sch,
                          uint16_t nb_dmrs_prb,
                          uint16_t nb_ptrs_prb,
                          uint16_t qm,
                          uint16_t R,
                          uint16_t beta_offset_csi1,
                          uint32_t sum_bits_in_codeblocks,
                          int delta_pusch,
                          bool is_rar_tx_retx,
                          bool transform_precoding)
{
  return get_pusch_tx_power_ue_core(mac,
                                    num_rb,
                                    start_prb,
                                    nb_symb_sch,
                                    nb_dmrs_prb,
                                    nb_ptrs_prb,
                                    qm,
                                    R,
                                    beta_offset_csi1,
                                    sum_bits_in_codeblocks,
                                    delta_pusch,
                                    is_rar_tx_retx,
                                    transform_precoding,
                                    NULL);
}

bool nr_ue_apply_deferred_pusch_tx_power_with_request(NR_UE_MAC_INST_t *mac,
                                                      nfapi_nr_ue_pusch_pdu_t *pusch_config_pdu,
                                                      uint64_t config_generation,
                                                      int *requested_power)
{
  if (requested_power)
    *requested_power = INT_MIN;
  if (!pusch_config_pdu->oai_deferred_tx_power || pusch_config_pdu->oai_deferred_config_generation != config_generation)
    return false;

  const bool transform_precoding = pusch_config_pdu->transform_precoding == NR_PUSCH_Config__transformPrecoder_enabled;

  const int tx_power = get_pusch_tx_power_ue_core(mac,
                                             pusch_config_pdu->rb_size,
                                             pusch_config_pdu->rb_start,
                                             pusch_config_pdu->nr_of_symbols,
                                             pusch_config_pdu->oai_deferred_nb_dmrs_prb,
                                             0, // TODO: count PTRS per RB
                                             pusch_config_pdu->qam_mod_order,
                                             pusch_config_pdu->target_code_rate,
                                             pusch_config_pdu->pusch_uci.beta_offset_csi1,
                                             pusch_config_pdu->pusch_data.tb_size << 3,
                                             pusch_config_pdu->oai_deferred_tpc_delta,
                                             pusch_config_pdu->oai_deferred_is_rar_tx_retx,
                                             transform_precoding,
                                             requested_power);
  if (tx_power == INT_MIN)
    return false;

  pusch_config_pdu->tx_power = tx_power;
  pusch_config_pdu->oai_deferred_tx_power = 0;
  return true;
}

bool nr_ue_apply_deferred_pusch_tx_power(NR_UE_MAC_INST_t *mac,
                                         nfapi_nr_ue_pusch_pdu_t *pusch_config_pdu,
                                         uint64_t config_generation)
{
  return nr_ue_apply_deferred_pusch_tx_power_with_request(mac, pusch_config_pdu, config_generation, NULL);
}

int get_srs_tx_power_ue(NR_UE_MAC_INST_t *mac,
                        NR_SRS_Resource_t *srs_resource,
                        NR_SRS_ResourceSet_t *srs_resource_set,
                        int delta_srs,
                        bool is_configured_for_pusch_on_current_bwp)
{
  NR_UE_UL_BWP_t *current_UL_BWP = mac->current_UL_BWP;
  AssertFatal(current_UL_BWP, "Missing configuration: need UL_BWP to calculate SRS tx power\n");
  AssertFatal(srs_resource_set->p0, "P0 mantatory present at configuration\n");
  int P_0_SRS = *srs_resource_set->p0;

  // alpha is optional, use same default as PUSCH
  const float alpha_factor_table[8] = {0.0f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f};
  float alpha = srs_resource_set->alpha ? alpha_factor_table[*srs_resource_set->alpha] : 1.0f;
  int m_srs_component =
      10 * log10(pow(2, current_UL_BWP->scs) * get_m_srs(srs_resource->freqHopping.c_SRS, srs_resource->freqHopping.b_SRS));

  // The allowed MPR for SRS, PUCCH formats 0, 1, 3 and 4, and PRACH shall be as specified for QPSK modulated DFTs-OFDM of
  // equivalent RB allocation. The allowed MPR for PUCCH format 2 shall be as specified for QPSK modulated CP-OFDM of equivalent RB
  // allocation.
  int P_CMAX = nr_get_Pcmax(mac->p_Max,
                            mac->nr_band,
                            mac->frame_structure.frame_type,
                            mac->frequency_range,
                            mac->current_UL_BWP->channel_bandwidth,
                            2,
                            false,
                            mac->current_UL_BWP->scs,
                            mac->current_UL_BWP->BWPSize,
                            true,
                            get_m_srs(srs_resource->freqHopping.c_SRS, srs_resource->freqHopping.b_SRS),
                            0); // TODO: Determine SRS start RB
  int P_CMIN = mac->current_UL_BWP->P_CMIN;
  const bool relative_tx = radio_gain_device_tx_relative_actuating();
  int64_t correction = 0;
  if (relative_tx
      && (!nr_ue_get_effective_tx_power_bounds(P_CMIN, P_CMAX, &P_CMIN, &P_CMAX) || !get_relative_tx_correction(mac, &correction)))
    return INT_MIN;

  int16_t pathloss;
  if (!compute_nr_SSB_PL(mac, &pathloss))
    return INT_MIN;

  const double raw_base = relative_tx ? trunc((double)P_0_SRS + alpha * pathloss + m_srs_component)
                                      : (int)(P_0_SRS + alpha * pathloss + m_srs_component);
  const double srs_power_without_h_b_f_c = raw_base + correction;

  // Power adjustment state
  int h_b_f_c = 0;
  bool update_srs_state = false;
  bool use_pusch_power_adjustment_state = srs_resource_set->srs_PowerControlAdjustmentStates == NULL;
  if (is_configured_for_pusch_on_current_bwp && use_pusch_power_adjustment_state) {
    // Case 1: Use PUSCH power control adjustment state
    h_b_f_c = mac->f_b_f_c;
  } else {
    // Case 2: Separate power control adjustment state
    AssertFatal(srs_resource_set->srs_PowerControlAdjustmentStates == NULL
                    || *srs_resource_set->srs_PowerControlAdjustmentStates
                           != NR_SRS_ResourceSet__srs_PowerControlAdjustmentStates_sameAsFci2,
                "Two PUSCH power adjustment states not supported");

    bool is_tpc_accumulation_provided = current_UL_BWP->srs_Config != NULL && current_UL_BWP->srs_Config->tpc_Accumulation != NULL;
    bool separate_pc_adjustment_state = srs_resource_set->srs_PowerControlAdjustmentStates
                                        && *srs_resource_set->srs_PowerControlAdjustmentStates
                                               == NR_SRS_ResourceSet__srs_PowerControlAdjustmentStates_separateClosedLoop;

    if (!is_tpc_accumulation_provided && (!is_configured_for_pusch_on_current_bwp || separate_pc_adjustment_state)) {
      update_srs_state = true;
      if (!current_UL_BWP->srs_power_control_initialized) {
        NR_PRACH_RESOURCES_t *prach = &mac->ra.prach_resources;
        const double DELTA_P_rampup_requested =
            relative_tx ? relative_ra_ramp(prach)
                        : (float)((prach->preamble_power_ramping_cnt - 1) * prach->preamble_power_ramping_step);
        double DELTA_P_rampup = relative_tx ? P_CMAX - ((double)P_0_SRS + m_srs_component + alpha * pathloss + correction)
                                            : (float)(P_CMAX - (P_0_SRS + m_srs_component + alpha * pathloss));
        DELTA_P_rampup = min(DELTA_P_rampup_requested, max(0, DELTA_P_rampup));
        if (relative_tx) {
          if (!checked_tx_adjustment(DELTA_P_rampup + mac->delta_msg2, &h_b_f_c))
            return INT_MIN;
        } else {
          h_b_f_c = (float)DELTA_P_rampup + mac->delta_msg2;
        }
      } else {
        h_b_f_c = current_UL_BWP->h_b_f_c;
        if (!((srs_power_without_h_b_f_c + current_UL_BWP->h_b_f_c >= P_CMAX && delta_srs > 0)
              || (srs_power_without_h_b_f_c + current_UL_BWP->h_b_f_c <= P_CMIN && delta_srs < 0))) {
          if (relative_tx) {
            if (!checked_tx_adjustment((double)h_b_f_c + delta_srs, &h_b_f_c))
              return INT_MIN;
          } else {
            h_b_f_c += delta_srs;
          }
        }
      }
    } else {
      // Case 3: No accumulation
      h_b_f_c = delta_srs;
    }
  }

  int srs_power_requested;
  int64_t raw_request = 0;
  if (relative_tx) {
    if (!relative_tx_request(raw_base + h_b_f_c, correction, &raw_request, &srs_power_requested))
      return INT_MIN;
  } else {
    srs_power_requested = (int)raw_base + h_b_f_c;
  }
  if (update_srs_state) {
    current_UL_BWP->srs_power_control_initialized = true;
    current_UL_BWP->h_b_f_c = h_b_f_c;
  }
  const int selected_power = relative_tx ? min(P_CMAX, max(P_CMIN, srs_power_requested)) : min(P_CMAX, srs_power_requested);
  if (relative_tx)
    record_relative_tx_power(mac,
                             FLIGHT_UE_TX_CHANNEL_SRS,
                             raw_request,
                             correction,
                             srs_power_requested,
                             P_CMIN,
                             P_CMAX,
                             selected_power);
  return selected_power;
}
