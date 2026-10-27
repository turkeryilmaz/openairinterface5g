/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*! \file PHY/NR_UE_TRANSPORT/nr_dlsch_decoding_slot.c
 */

#include "PHY/defs_nr_UE.h"
#include "PHY/CODING/coding_extern.h"
#include "PHY/CODING/coding_defs.h"
#include "PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h"
#include "PHY/NR_UE_TRANSPORT/nr_transport_proto_ue.h"
#include "SCHED_NR_UE/defs.h"
#include "SIMULATION/TOOLS/sim.h"
#include "executables/nr-uesoftmodem.h"
#include "PHY/CODING/nrLDPC_extern.h"
#include "common/utils/nr/nr_common.h"
#include "openair1/PHY/TOOLS/phy_scope_interface.h"
#include "nfapi/open-nFAPI/nfapi/public_inc/nfapi_nr_interface.h"
#include "PHY/nr_phy_common/inc/nr_phy_common.h"
#include "common/utils/LOG/flight_recorder.h"
#include "SCHED_NR_UE/harq_nr.h"

/* These words are shared with the gNB grant record. Reject values that do not
 * fit instead of silently changing the evidence by truncation. */
static int64_t flight_ue_pdsch_geometry(const fapi_nr_dl_config_dlsch_pdu_rel15_t *config,
                                        const fapi_nr_dl_cw_info_t *cw,
                                        int number_rbs)
{
  if (!config || config->start_rb > 511 || number_rbs < 0 || number_rbs > 511 || config->BWPStart > 511 || config->BWPSize > 511
      || config->start_symbol > 15 || config->number_symbols > 15 || cw->mcs > 31 || cw->qamModOrder > 15 || cw->Nl > 15
      || config->mcs_table > 3 || cw->ldpcBaseGraph > 3 || config->dmrsConfigType > 1 || config->resource_alloc > 1)
    return INT64_MIN;
  return (uint64_t)config->start_rb | ((uint64_t)number_rbs << 9) | ((uint64_t)config->BWPStart << 18)
         | ((uint64_t)config->BWPSize << 27) | ((uint64_t)config->start_symbol << 36) | ((uint64_t)config->number_symbols << 40)
         | ((uint64_t)cw->mcs << 44) | ((uint64_t)cw->qamModOrder << 49) | ((uint64_t)cw->Nl << 53)
         | ((uint64_t)config->mcs_table << 57) | ((uint64_t)cw->ldpcBaseGraph << 59) | ((uint64_t)config->dmrsConfigType << 61)
         | ((uint64_t)config->resource_alloc << 62);
}

static int64_t flight_ue_pdsch_coding(const fapi_nr_dl_cw_info_t *cw, const fapi_nr_dl_config_dlsch_pdu_rel15_t *config, int G)
{
  if (cw->TBS > 0xffffffU)
    return INT64_MIN;
  /* The indication has no immutable demodulation configuration or G. Its stage
   * makes these fields unavailable, even though the unused packed bits are 0. */
  if (!config)
    return cw->TBS;
  if (G < 0 || G > 0xffffff || config->dlDmrsSymbPos > 0x3fff)
    return INT64_MIN;
  return (uint64_t)cw->TBS | ((uint64_t)G << 24) | ((uint64_t)config->dlDmrsSymbPos << 48);
}

/* The decoder's input stays owned by this work item until it returns. Sample
 * at most 64 bin midpoints: fixed work, without copying the codeword or claiming
 * a complete distribution. Call only after the existing evidence selection. */
static void flight_ue_pdsch_llr(int64_t identity, int64_t epoch, int64_t rx_slot, const int16_t *llr, int count)
{
  if (!llr || count <= 0)
    return;
  const unsigned int n = count < 64 ? count : 64;
  uint32_t zeros = 0, units = 0, rails = 0, sum_abs = 0;
  int32_t minimum = INT16_MAX, maximum = INT16_MIN;
  for (unsigned int i = 0; i < n; ++i) {
    const uint64_t index = ((UINT64_C(2) * i + 1) * (unsigned int)count) / (2 * n);
    const int32_t value = llr[index];
    const uint32_t magnitude = value < 0 ? -value : value;
    zeros += value == 0;
    units += magnitude <= 1;
    rails += value == INT16_MIN || value == INT16_MAX;
    sum_abs += magnitude;
    if (value < minimum)
      minimum = value;
    if (value > maximum)
      maximum = value;
  }
  const uint64_t counts = n | ((uint64_t)zeros << 16) | ((uint64_t)units << 32) | ((uint64_t)rails << 48);
  const uint64_t extrema = (uint16_t)minimum | ((uint64_t)(uint16_t)maximum << 16);
  flight_recorder_emit(FLIGHT_EVENT_UE_PDSCH_LLR, identity, epoch, rx_slot, counts, sum_abs, extrema);
}

void nr_ue_record_pdsch_result(const PHY_VARS_NR_UE *ue,
                               const UE_nr_rxtx_proc_t *proc,
                               const NR_UE_DLSCH_t *dlsch,
                               int cw_idx,
                               int harq_pid,
                               const fapi_nr_dl_config_dlsch_pdu_rel15_t *config,
                               int number_rbs,
                               int G,
                               const nr_ue_pdsch_diagnostic_t *diagnostic)
{
  if (!flight_recorder_enabled() || cw_idx < 0 || cw_idx >= 2 || harq_pid < 0 || harq_pid >= NR_MAX_HARQ_PROCESSES)
    return;
  const NR_DL_UE_HARQ_t *harq = nr_ue_dl_harq_context_const(ue, proc, dlsch, cw_idx, harq_pid);
  const bool owner_matches = harq->activated_frame == proc->frame_rx && harq->activated_slot == proc->nr_slot_rx;
  const bool indication = diagnostic->stage == NR_PDSCH_DIAG_INDICATION;
  const bool failed = diagnostic->reason != NR_PDSCH_DIAG_NORMAL || !owner_matches || !harq->decodeResult
                      || (indication && !diagnostic->indication_ack) || (diagnostic->segment_checked && !diagnostic->segment_ok)
                      || (diagnostic->global_checked && !diagnostic->global_ok) || diagnostic->zero_rejected;
  const int slots = ue->frame_parms.slots_per_frame;
  const int64_t rx_slot = proc->hfn_rx >= 0 && proc->frame_rx >= 0 && proc->frame_rx < MAX_FRAME_NUMBER && slots > 0
                                  && proc->nr_slot_rx >= 0 && proc->nr_slot_rx < slots
                              ? ((int64_t)proc->hfn_rx * MAX_FRAME_NUMBER + proc->frame_rx) * slots + proc->nr_slot_rx
                              : INT64_MIN;
  const uint64_t key = proc->flight_sync_epoch * UINT64_C(0x9e3779b97f4a7c15) ^ (uint64_t)rx_slot ^ ((uint64_t)dlsch->rnti << 32)
                       ^ ((uint64_t)cw_idx << 48) ^ ((uint64_t)ue->Mod_id << 56);
  if (!flight_recorder_sample(FLIGHT_SAMPLE_UE_PDSCH, key, failed))
    return;

  const int64_t identity = (uint64_t)ue->Mod_id | ((uint64_t)dlsch->rnti << 16) | ((uint64_t)cw_idx << 32)
                           | ((uint64_t)dlsch->rnti_type << 40) | ((uint64_t)diagnostic->stage << 48);
  const int64_t epoch = proc->flight_sync_epoch <= INT64_MAX ? (int64_t)proc->flight_sync_epoch : INT64_MIN;
  uint64_t result = harq_pid | ((uint64_t)diagnostic->round << 5) | ((uint64_t)(dlsch->cw_info.rv & 3) << 13)
                    | ((uint64_t)dlsch->cw_info.new_data_indicator << 15) | ((uint64_t)diagnostic->first_rx << 16)
                    | ((uint64_t)diagnostic->clear_requested << 17) | ((uint64_t)diagnostic->segment_checked << 18)
                    | ((uint64_t)diagnostic->segment_ok << 19) | ((uint64_t)diagnostic->global_checked << 20)
                    | ((uint64_t)diagnostic->global_ok << 21) | ((uint64_t)diagnostic->zero_rejected << 22)
                    | ((uint64_t)harq->decodeResult << 23) | ((uint64_t)owner_matches << 24)
                    | ((uint64_t)diagnostic->indication_ack << 25) | ((uint64_t)diagnostic->reason << 26);
  if (diagnostic->reason == NR_PDSCH_DIAG_DECODER_ERROR) {
    result |= (uint64_t)(uint32_t)diagnostic->decoder_error << 32;
  } else if (diagnostic->decoder_fields_valid && harq->processedSegments <= UINT16_MAX && harq->C <= UINT16_MAX) {
    result |= UINT64_C(1) << 29;
    result |= (uint64_t)harq->processedSegments << 32 | (uint64_t)harq->C << 48;
  }
  flight_recorder_emit(FLIGHT_EVENT_UE_PDSCH_RESULT,
                       identity,
                       epoch,
                       rx_slot,
                       harq_pid <= 31 && dlsch->cw_info.rv <= 3 && diagnostic->reason <= 7 ? (int64_t)result : INT64_MIN,
                       flight_ue_pdsch_coding(&dlsch->cw_info, config, G),
                       flight_ue_pdsch_geometry(config, &dlsch->cw_info, number_rbs));
  if (indication)
    return;

  const radio_gain_sample_context_t *context = &proc->rx_gain_context;
  const bool finite_gain = context->present && isfinite(context->rx_gain_db);
  const double gain_mdb = finite_gain ? context->rx_gain_db * 1000.0 : 0;
  const int64_t gain = finite_gain && gain_mdb >= -0x1p63 && gain_mdb < 0x1p63 ? llround(gain_mdb) : INT64_MIN;
  const int64_t generation = context->present && context->generation <= INT64_MAX ? (int64_t)context->generation : INT64_MIN;
  const uint64_t owner = harq->activated_frame >= 0 && harq->activated_frame < MAX_FRAME_NUMBER && harq->activated_slot >= 0
                                 && harq->activated_slot < slots
                             ? (uint64_t)harq->activated_frame * 1000 + harq->activated_slot
                             : UINT32_MAX;
  const uint64_t flags = context->present | ((uint64_t)context->valid << 1) | ((uint64_t)context->level_valid << 2)
                         | ((uint64_t)(context->near_rail_components != 0) << 3) | ((uint64_t)finite_gain << 4)
                         | ((uint64_t)radio_gain_sample_measurement_valid(context) << 5);
  flight_recorder_emit(FLIGHT_EVENT_UE_PDSCH_RX_CONTEXT, identity, epoch, rx_slot, generation, gain, owner | (flags << 32));
  if (config) {
    /* Capture the work item's actual PHY inputs under the result's selection;
     * intended RRC defaults cannot establish what this decoder consumed. */
    const int64_t sequences = config->nscid <= 1 && config->refPoint <= 1
                                  ? (uint64_t)config->dlDataScramblingId | ((uint64_t)config->dlDmrsScramblingId << 16)
                                        | ((uint64_t)config->dmrs_ports << 32) | ((uint64_t)config->nscid << 48)
                                        | ((uint64_t)config->refPoint << 56)
                                  : INT64_MIN;
    const int64_t mapping = (unsigned int)config->vrb_to_prb_mapping <= UINT8_MAX
                                ? (uint64_t)config->n_dmrs_cdm_groups | ((uint64_t)config->vrb_to_prb_mapping << 8)
                                      | ((uint64_t)config->pduBitmap << 16) | ((uint64_t)config->numCsiRsForRateMatching << 32)
                                : INT64_MIN;
    const int64_t limits = (uint64_t)config->tbslbrm | ((uint64_t)dlsch->cw_info.targetCodeRate << 32);
    flight_recorder_emit(FLIGHT_EVENT_UE_PDSCH_INPUT, identity, epoch, rx_slot, sequences, mapping, limits);
  }
  if (diagnostic->stage == NR_PDSCH_DIAG_DECODE)
    flight_ue_pdsch_llr(identity, epoch, rx_slot, diagnostic->llr, diagnostic->llr_count);
}

static extended_kpi_ue kpiStructure = {0};

extended_kpi_ue* getKPIUE(void) {
  return &kpiStructure;
}

void nr_ue_dlsch_init(NR_UE_DLSCH_t *dlsch_list, int num_dlsch, uint8_t max_ldpc_iterations) {
  for (int i=0; i < num_dlsch; i++) {
    NR_UE_DLSCH_t *dlsch = dlsch_list + i;
    memset(dlsch, 0, sizeof(NR_UE_DLSCH_t));
    dlsch->max_ldpc_iterations = max_ldpc_iterations;
  }
}

void nr_dlsch_unscrambling(int16_t *llr, uint32_t size, uint8_t q, uint32_t Nid, uint32_t n_RNTI)
{
  nr_codeword_unscrambling(llr, size, q, Nid, n_RNTI);
}

/*! \brief Prepare necessary parameters for nrLDPC_coding_interface
 */
void nr_dlsch_decoding(PHY_VARS_NR_UE *phy_vars_ue,
                       const UE_nr_rxtx_proc_t *proc,
                       NR_UE_DLSCH_t *dlsch,
                       int cw_idx,
                       fapi_nr_dl_config_dlsch_pdu_rel15_t *dlsch_config,
                       int16_t *dlsch_llr,
                       uint8_t *b,
                       int number_rbs,
                       int G)
{
  nrLDPC_TB_decoding_parameters_t TB_parameters = {0};
  nrLDPC_slot_decoding_parameters_t slot_parameters = {
    .frame = proc->frame_rx,
    .slot = proc->nr_slot_rx,
    .nb_TBs = 1,
    .threadPool = &get_nrUE_params()->Tpool,
    .TBs = &TB_parameters
  };

  uint8_t dmrs_Type = dlsch_config->dmrsConfigType;
  int harq_pid = dlsch_config->harq_process_nbr;
  AssertFatal(dmrs_Type == 0 || dmrs_Type == 1, "Illegal dmrs_type %d\n", dmrs_Type);
  fapi_nr_dl_cw_info_t *cw_info = &dlsch->cw_info;
  NR_DL_UE_HARQ_t *harq_process = nr_ue_dl_harq_context(phy_vars_ue, proc, dlsch, cw_idx, harq_pid);
  nr_ue_pdsch_diagnostic_t diagnostic = {.stage = NR_PDSCH_DIAG_DECODE,
                                         .round = harq_process->DLround,
                                         .first_rx = harq_process->first_rx == 1,
                                         .llr = dlsch_llr,
                                         .llr_count = G};
  if (harq_process->activated_frame != proc->frame_rx || harq_process->activated_slot != proc->nr_slot_rx) {
    diagnostic.stage = NR_PDSCH_DIAG_EARLY_RETURN;
    diagnostic.reason = NR_PDSCH_DIAG_LATE_OWNER;
    nr_ue_record_pdsch_result(phy_vars_ue, proc, dlsch, cw_idx, harq_pid, dlsch_config, number_rbs, G, &diagnostic);
    LOG_W(PHY, "%d.%d DLSCH harq %d late decode aborted, re-armed %d.%d\n",
          proc->frame_rx, proc->nr_slot_rx, harq_pid, harq_process->activated_frame, harq_process->activated_slot);
    return;
  }
  LOG_D(PHY, "Round %d RV idx %d\n", harq_process->DLround, cw_info->rv);
  uint8_t nb_re_dmrs;
  if (dmrs_Type == NFAPI_NR_DMRS_TYPE1)
    nb_re_dmrs = 6 * dlsch_config->n_dmrs_cdm_groups;
  else
    nb_re_dmrs = 4 * dlsch_config->n_dmrs_cdm_groups;
  uint16_t dmrs_length = get_num_dmrs(dlsch_config->dlDmrsSymbPos);

  TB_parameters.harq_unique_pid = nr_ue_dl_harq_context_id(phy_vars_ue, proc, dlsch, cw_idx, harq_pid);
  TB_parameters.G = G;
  TB_parameters.nb_rb = number_rbs;
  TB_parameters.Qm = cw_info->qamModOrder;
  TB_parameters.mcs = cw_info->mcs;
  TB_parameters.nb_layers = cw_info->Nl;
  TB_parameters.BG = cw_info->ldpcBaseGraph;
  TB_parameters.A = cw_info->TBS;
  TB_parameters.processedSegments = &harq_process->processedSegments;

  float Coderate = (float)cw_info->targetCodeRate / 10240.0f;

  LOG_D(PHY,
        "%d.%d DLSCH %d Decoding, harq_pid %d TBS %d G %d nb_re_dmrs %d length dmrs %d mcs %d Nl %d nb_symb_sch %d nb_rb %d Qm %d "
        "Coderate %f\n",
        slot_parameters.frame,
        slot_parameters.slot,
        cw_idx,
        harq_pid,
        cw_info->TBS,
        G,
        nb_re_dmrs,
        dmrs_length,
        TB_parameters.mcs,
        TB_parameters.nb_layers,
        dlsch_config->number_symbols,
        TB_parameters.nb_rb,
        TB_parameters.Qm,
        Coderate);

  if (harq_process->first_rx == 1) {
    // This is a new packet, so compute quantities regarding segmentation
    nr_segmentation(NULL,
                    NULL,
                    lenWithCrc(1, TB_parameters.A), // We give a max size in case of 1 segment
                    &TB_parameters.C,
                    &TB_parameters.K,
                    &TB_parameters.Z, // [hna] Z is Zc
                    &TB_parameters.F,
                    TB_parameters.BG);
    harq_process->C = TB_parameters.C;
    harq_process->K = TB_parameters.K;
    harq_process->Z = TB_parameters.Z;
    harq_process->F = TB_parameters.F;

    if (harq_process->C > MAX_NUM_NR_XLSCH_SEGMENTS_PER_LAYER * TB_parameters.nb_layers) {
      diagnostic.stage = NR_PDSCH_DIAG_EARLY_RETURN;
      diagnostic.reason = NR_PDSCH_DIAG_SEGMENT_LIMIT;
      nr_ue_record_pdsch_result(phy_vars_ue, proc, dlsch, cw_idx, harq_pid, dlsch_config, number_rbs, G, &diagnostic);
      LOG_E(PHY, "nr_segmentation.c: too many segments %d, A %d\n", harq_process->C, TB_parameters.A);
      return;
    }

    if (LOG_DEBUGFLAG(DEBUG_DLSCH_DECOD) && (!slot_parameters.frame % 100))
      LOG_I(PHY, "K %d C %d Z %d nl %d \n", harq_process->K, harq_process->C, harq_process->Z, TB_parameters.nb_layers);
  } else {
    // This is not a new packet, so retrieve previously computed quantities regarding segmentation
    TB_parameters.C = harq_process->C;
    TB_parameters.K = harq_process->K;
    TB_parameters.Z = harq_process->Z;
    TB_parameters.F = harq_process->F;
  }

  if (LOG_DEBUGFLAG(DEBUG_DLSCH_DECOD))
    LOG_I(PHY, "Segmentation: C %d, K %d\n", harq_process->C, harq_process->K);

  TB_parameters.d_to_be_cleared = harq_process->first_rx == 1;
  diagnostic.clear_requested = TB_parameters.d_to_be_cleared;
  /* Buffer now holds this TB. Clear first_rx only after that, so a skipped decode still re-segments. */
  harq_process->first_rx = 0;
  /* Restart llrLen when the buffer is cleared, even if DLround is already non-zero. */
  const int llr_round = TB_parameters.d_to_be_cleared ? 0 : harq_process->DLround;

  TB_parameters.max_ldpc_iterations = dlsch->max_ldpc_iterations;
  TB_parameters.rv_index = cw_info->rv;
  TB_parameters.tbslbrm = dlsch_config->tbslbrm;
  TB_parameters.abort_decode = &harq_process->abort_decode;
  set_abort(&harq_process->abort_decode, false);

  TB_parameters.llr = dlsch_llr;
  LOG_D(NR_PHY,
        "Decoding C %d, Qm %d, TB_parameters.llr %p\n",
        TB_parameters.C,
        TB_parameters.Qm,
        TB_parameters.llr);
  int E = nr_get_E(TB_parameters.G, TB_parameters.C, TB_parameters.Qm, TB_parameters.nb_layers, 0);
  if (E < 0) {
    diagnostic.stage = NR_PDSCH_DIAG_EARLY_RETURN;
    diagnostic.reason = NR_PDSCH_DIAG_INVALID_E;
    nr_ue_record_pdsch_result(phy_vars_ue, proc, dlsch, cw_idx, harq_pid, dlsch_config, number_rbs, G, &diagnostic);
    return;
  }
#ifdef LDPC_CUDA
  uint8_t *c = harq_process->c; // written by the GPU: mapped memory
#else
  // decoded segments, segment r at r * K / 8: only used during this call
  uint8_t c[TB_parameters.C * (TB_parameters.K >> 3)] __attribute__((aligned(32)));
#endif
  TB_parameters.c = c;
  TB_parameters.d = harq_process->d;
  TB_parameters.E = E;
  TB_parameters.E2 = TB_parameters.E;
  TB_parameters.first_rE2 = TB_parameters.C;
  for (int r = 1; r < TB_parameters.C; r++) {
    int Er = nr_get_E(TB_parameters.G, TB_parameters.C, TB_parameters.Qm, TB_parameters.nb_layers, r);
    if (Er != TB_parameters.E) {
      TB_parameters.E2 = Er;
      TB_parameters.first_rE2 = r;
      break;
    }
  }
  TB_parameters.R = nr_get_R_ldpc_decoder(TB_parameters.rv_index,
                                          TB_parameters.E,
                                          TB_parameters.BG,
                                          TB_parameters.Z,
                                          &harq_process->llrLen,
                                          llr_round);
  for (int r = 0; r < TB_parameters.C; r++)
    TB_parameters.decodeSuccess[r] = false;

  for (int r = 0; r < TB_parameters.C; r++) {
    reset_single_meas(&TB_parameters.ts_ldpc_decode[r]);
    int Etmp = nr_get_E(TB_parameters.G, TB_parameters.C, TB_parameters.Qm, TB_parameters.nb_layers, r);
    if (Etmp != TB_parameters.E) {
      TB_parameters.E2 = Etmp;
      TB_parameters.R2 = nr_get_R_ldpc_decoder(TB_parameters.rv_index,
                                               TB_parameters.E2,
                                               TB_parameters.BG,
                                               TB_parameters.Z,
                                               &harq_process->llrLen,
                                               llr_round);
      TB_parameters.first_rE2 = r;
      break;
    }
  }

  int ret_decoder = phy_vars_ue->nrLDPC_coding_interface.nrLDPC_coding_decoder(&slot_parameters);

  if (ret_decoder != 0) {
    diagnostic.stage = NR_PDSCH_DIAG_EARLY_RETURN;
    diagnostic.reason = NR_PDSCH_DIAG_DECODER_ERROR;
    diagnostic.decoder_error = ret_decoder;
    nr_ue_record_pdsch_result(phy_vars_ue, proc, dlsch, cw_idx, harq_pid, dlsch_config, number_rbs, G, &diagnostic);
    LOG_E(PHY, "nrLDPC_coding_decoder returned an error: %d\n", ret_decoder);
    return;
  }

  bool crcok = true;
  for (int r = 0; r < TB_parameters.C; r++) {
    merge_single_meas(&phy_vars_ue->phy_cpu_stats.cpu_time_stats[DLSCH_LDPC_DECODING_STATS], &TB_parameters.ts_ldpc_decode[r]);

    if (TB_parameters.decodeSuccess[r] == false && crcok) {
      LOG_D(PHY, "downlink segment error %d/%d\n", r, harq_process->C);
      crcok = false;
    }
  }
  diagnostic.segment_checked = true;
  diagnostic.segment_ok = crcok;
  diagnostic.decoder_fields_valid = true;

  if (crcok) {
    uint8_t *output = b;
    const uint8_t *in = c;
    const int sz = (harq_process->K - harq_process->F) / 8 - (harq_process->C > 1 ? 3 : 0);
    for (int r = 0; r < TB_parameters.C; r++) {
      memcpy(output, in, sz);
      output += sz;
      in += harq_process->K / 8;
    }
  } else {
    LOG_D(PHY, "frame=%d, slot=%d, first_rx=%d, rv_index=%d\n",
          proc->frame_rx, proc->nr_slot_rx, TB_parameters.d_to_be_cleared, cw_info->rv);
  }

  kpiStructure.nb_total++;
  kpiStructure.blockSize = cw_info->TBS;
  kpiStructure.dl_mcs = cw_info->mcs;
  kpiStructure.nofRBs = number_rbs;

  harq_process->decodeResult = harq_process->processedSegments == harq_process->C;

  if (harq_process->decodeResult && harq_process->C > 1) {
    /* check global CRC */
    // we have regrouped the transport block
    diagnostic.global_checked = true;
    diagnostic.global_ok = check_crc(b, lenWithCrc(1, cw_info->TBS), crcType(1, cw_info->TBS));
    if (!diagnostic.global_ok) {
      LOG_E(PHY,
            " Frame %d.%d LDPC global CRC fails, but individual LDPC CRC succeeded. %d segs "
            "(harq_pid %d cw %d first_rx %d round %d rv %d clear %d | TBS %d A %d K %d Z %d F %d "
            "| E %d E2 %d first_rE2 %d R %d R2 %d Qm %d Nl %d)\n",
            proc->frame_rx,
            proc->nr_slot_rx,
            harq_process->C,
            harq_pid,
            cw_idx,
            harq_process->first_rx,
            harq_process->DLround,
            cw_info->rv,
            TB_parameters.d_to_be_cleared,
            cw_info->TBS,
            TB_parameters.A,
            harq_process->K,
            harq_process->Z,
            harq_process->F,
            TB_parameters.E,
            TB_parameters.E2,
            TB_parameters.first_rE2,
            TB_parameters.R,
            TB_parameters.R2,
            TB_parameters.Qm,
            TB_parameters.nb_layers);
      harq_process->decodeResult = false;
    }
  }

  if (harq_process->decodeResult) {
    // We search only a reccuring OAI error that propagates all 0 packets with a 0 CRC, so we
    const int sz = cw_info->TBS / 8;
    if (b[sz] == 0 && b[sz + 1] == 0) {
      // do the check only if the 2 first bytes of the CRC are 0 (it can be CRC16 or CRC24)
      int i = 0;
      while (b[i] == 0 && i < sz)
        i++;
      if (i == sz) {
        diagnostic.zero_rejected = true;
        LOG_E(PHY,
              "received all 0 pdu (TBS %d, mcs %d, C %d, nb_rb %d, decodedSegments %d) consider it false reception, even if the "
              "TS 38.212 7.2.1 says only we should attach the "
              "corresponding CRC, and nothing prevents to have a all 0 packet\n",
              cw_info->TBS,
              cw_info->mcs,
              harq_process->C,
              number_rbs,
              harq_process->processedSegments);
        harq_process->decodeResult = false;
      }
    }
  }

  nr_ue_record_pdsch_result(phy_vars_ue, proc, dlsch, cw_idx, harq_pid, dlsch_config, number_rbs, G, &diagnostic);

  /* LOG_D only: this runs on a SCHED_FIFO thread; LOG_I formatting was enough to miss slot deadlines. */
  if (harq_process->DLround > 0 || !harq_process->decodeResult)
    LOG_D(PHY, "%d.%d DL HARQ combine harq %d r%d rv %d %s cleared %d llrLen %d E %d G %d\n",
          proc->frame_rx, proc->nr_slot_rx, harq_pid, harq_process->DLround, TB_parameters.rv_index,
          harq_process->decodeResult ? "ok" : "nok", TB_parameters.d_to_be_cleared,
          harq_process->llrLen, TB_parameters.E, TB_parameters.G);

  if (harq_process->decodeResult) {
    LOG_D(PHY, "%d.%d DLSCH received ok \n", proc->frame_rx, proc->nr_slot_rx);
    /* Only retire if this decode still owns the PID; a late finish must not idle a newer grant. */
    if (harq_process->activated_frame == proc->frame_rx && harq_process->activated_slot == proc->nr_slot_rx) {
      harq_process->status = NR_SCH_IDLE;
    } else {
      LOG_W(PHY, "%d.%d DLSCH harq %d decoded ok but re-armed %d.%d, not retiring\n",
            proc->frame_rx, proc->nr_slot_rx, harq_pid, harq_process->activated_frame, harq_process->activated_slot);
    }
    dlsch->last_iteration_cnt = dlsch->max_ldpc_iterations - 1;
  } else {
    LOG_D(PHY, "%d.%d DLSCH received nok \n", proc->frame_rx, proc->nr_slot_rx);
    kpiStructure.nb_nack++;
    dlsch->last_iteration_cnt = dlsch->max_ldpc_iterations;
    UEdumpScopeData(phy_vars_ue, proc->nr_slot_rx, proc->frame_rx, "DLSCH_NACK");
  }

  LOG_D(PHY,
        "%d.%d DLSCH Decoded, harq_pid %d, cw_idx %d round %d, result: %d TBS %d (%d) G %d nb_re_dmrs %d length dmrs %d mcs %d Nl %d "
        "nb_symb_sch %d "
        "nb_rb %d Qm %d Coderate %f\n",
        proc->frame_rx,
        proc->nr_slot_rx,
        harq_pid,
        cw_idx,
        harq_process->DLround,
        harq_process->decodeResult,
        cw_info->TBS,
        cw_info->TBS / 8,
        G,
        nb_re_dmrs,
        dmrs_length,
        cw_info->mcs,
        cw_info->Nl,
        dlsch_config->number_symbols,
        number_rbs,
        cw_info->qamModOrder,
        Coderate);
}
