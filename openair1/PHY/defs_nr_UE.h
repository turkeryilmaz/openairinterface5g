/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*!
 *\brief Top-level constants and data structures definitions for NR UE
 */
#ifndef __PHY_DEFS_NR_UE__H__
#define __PHY_DEFS_NR_UE__H__

#ifdef __cplusplus
#include <atomic>
#ifndef _Atomic
#define _Atomic(X) std::atomic< X >
#endif
#endif

#include "defs_nr_common.h"
#include "PHY/defs_nr_sl_UE.h"
#include "openair1/PHY/nr_phy_common/inc/nr_ue_phy_meas.h"
#include "common/utils/threadPool/task_ans.h"
#include <malloc.h>
#include "fapi_nr_ue_interface.h"
#include "common/utils/barrier/barrier.h"
#include "common/utils/actor/actor.h"
#include "executables/nr-ue-tx-deadline.h"
//#include "openair1/SCHED_NR_UE/defs.h"

#define msg(aRGS...) LOG_D(PHY, ##aRGS)
// use msg in the real-time thread context
#define msg_nrt printf
// use msg_nrt in the non real-time context (for initialization, ...)
#ifndef malloc16
    #define malloc16(x) memalign(32,x)
#endif
#define free16(y,x) free(y)
#define openair_free(y,x) free((y))
#define PAGE_SIZE 4096

#define virt_to_phys(x) (x)
#define openair_sched_exit() exit(-1)

#define bzero(s,n) (memset((s),0,(n)))

// Set the number of barriers for processSlotTX to 512. This value has to be at least 483 for NTN where
// DL-to-UL offset is up to 483. The selected value is also half of the frame range so that
// (slot + frame * slots_per_frame) % NUM_PROCESS_SLOT_TX_BARRIERS is contiguous between the last slot of
// frame 1023 and first slot of frame 0
// e.g. in numerology 1:
//       (19 + 1023 * 20) % 512 = 511
//       (0  + 0 * 20) % 512 = 0
#define NUM_PROCESS_SLOT_TX_BARRIERS 512

// Keep extended live PRACH writes disjoint from the following slot's retained samples.
#define NR_UE_TX_SLOT_BUFFER_FACTOR 2

// CSI for tracking can have up to 2 resources per slot
#define MAX_CSI_RES_SLOT 2
// Threshold to change radio frequency
#define TRS_CFO_THRESH 500

#include "impl_defs_nr.h"
// This is for ULSCH RX structures used for Sidelink
#include "defs_gNB.h"
#include "time_meas.h"
#include "PHY/CODING/coding_defs.h"
#include "PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h"
#include "PHY/TOOLS/tools_defs.h"
#include "common/platform_types.h"
#include "radio/COMMON/radio_gain_samples.h"
#include "NR_UE_TRANSPORT/nr_transport_ue.h"
#include "NR_UE_TRANSPORT/nr_prach_lut.h"
#include "openair1/PHY/defs_common.h"

#if defined(UPGRADE_RAT_NR)
  #include "PHY/NR_REFSIG/ss_pbch_nr.h"
#endif

#include <pthread.h>
#include <string.h>
#include "NR_UE_PHY_INTERFACE/NR_IF_Module.h"

/// Context data structure for gNB subframe processing
typedef struct {
  /// Component Carrier index
  uint8_t CC_id;
  /// Last RX timestamp
  openair0_timestamp_t timestamp_rx;
} UE_nr_proc_t;

#define debug_msg if (((mac_xface->frame%100) == 0) || (mac_xface->frame < 50)) msg

#define NEIGHBOR_CELL_MAX_CONSECUTIVE_FAILURES 10

typedef struct {
  int ssb_slot;
  int pss_search_start;
  int pss_search_length;
  uint32_t ssb_rsrp;
  int ssb_rsrp_dBm;
  int consec_fail; // Counter for consecutive detection failures
  bool valid_meas;
} neighboring_cell_info_t;

typedef struct {
  uint8_t decoded_output[3]; // PBCH paylod not larger than 3B
  uint8_t xtra_byte;
} fapiPbch_t;

typedef struct {
  uint64_t generation;
  unsigned int n0_power_avg;
  bool valid;
} nr_ue_noise_snapshot_t;

typedef struct {
  // RRC measurements
  uint32_t rssi;
  int n_adj_cells;
  uint32_t rsrp[7];
  short rsrp_dBm[7];
  int ssb_rsrp_dBm[64];
  float ssb_sinr_dB[64];
  // common measurements
  //! total estimated noise power (linear)
  unsigned int n0_power_tot;
  //! total estimated noise power (dB)
  short n0_power_tot_dB;
  //! average estimated noise power (linear)
  unsigned int n0_power_avg;
  //! average estimated noise power (dB)
  short n0_power_avg_dB;
  //! total estimated noise power (dBm)
  short n0_power_tot_dBm;

  // UE measurements
  //! estimated received spatial signal power (linear)
  fourDimArray_t *rx_spatial_power;
  //! estimated received spatial signal power (dB)
  fourDimArray_t *rx_spatial_power_dB;

  /// estimated received signal power (sum over all TX/RX antennas)
  int rx_power_tot[NUMBER_OF_CONNECTED_gNB_MAX]; // NEW
  /// estimated received signal power (sum over all TX/RX antennas)
  short rx_power_tot_dB[NUMBER_OF_CONNECTED_gNB_MAX]; // NEW

  //! estimated received signal power (sum of all TX/RX antennas, time average)
  int rx_power_avg[NUMBER_OF_CONNECTED_gNB_MAX];
  //! estimated received signal power (sum of all TX/RX antennas, time average, in dB)
  short rx_power_avg_dB[NUMBER_OF_CONNECTED_gNB_MAX];

  /// SINR (sum of all TX/RX antennas, in dB)
  int wideband_cqi_tot[NUMBER_OF_CONNECTED_gNB_MAX];
  /// SINR (sum of all TX/RX antennas, time average, in dB)
  int wideband_cqi_avg[NUMBER_OF_CONNECTED_gNB_MAX];

  //! estimated rssi (dBm)
  short rx_rssi_dBm[NUMBER_OF_CONNECTED_gNB_MAX];

  /// Number of RX Antennas
  unsigned char nb_antennas_rx;

  /// Info about neighboring cells to perform the measurements
  neighboring_cell_info_t neighboring_cell_info[NUMBER_OF_NEIGHBORING_CELLS_MAX];
  _Atomic(bool) meas_request_pending;
  _Atomic(bool) search_new_cells_pending;
  int last_blind_slot;
  int last_slot;
  /// slot of the frame cycle (frame * slots_per_frame + slot) of the last neighboring cell measurement, -1 if none
  int last_meas_slot;
  /* Accessed only with __atomic builtins because copied measurement tasks can
   * complete out of order. A generation of zero is valid. */
  uint64_t latest_rx_gain_generation;
  /* The serial PBCH measurement path is the only writer. The sequence
   * brackets a generation, average-noise, and validity snapshot for PDSCH
   * and SSB report consumers. */
  uint32_t n0_power_avg_snapshot_sequence;
  uint64_t n0_power_avg_snapshot_generation;
  unsigned int n0_power_avg_snapshot;
  bool n0_power_avg_snapshot_valid;
} PHY_NR_MEASUREMENTS;

typedef struct {
  bool active[2];
  fapi_nr_ul_config_pucch_pdu pucch_pdu[2];
} NR_UE_PUCCH;

typedef struct {
  /// \brief Holds the transmit data in time domain.
  /// For IFFT_FPGA this points to the same memory as PHY_vars->tx_vars[a].TX_DMA_BUFFER.
  /// - first index: tx antenna [0..nb_antennas_tx[
  /// - second index: sample [0..NR_UE_TX_SLOT_BUFFER_FACTOR * samples_per_frame[ (one frame for sidelink)
  c16_t **txData;

  /// \brief Holds the received data in time domain.
  /// Should point to the same memory as PHY_vars->rx_vars[a].RX_DMA_BUFFER.
  /// - first index: rx antenna [0..nb_antennas_rx[
  /// - second index: sample [0..2*FRAME_LENGTH_COMPLEX_SAMPLES+2048[
  c16_t **rxdata;

  /// estimated frequency offset (in radians) for all subcarriers
  int32_t freq_offset;
} NR_UE_COMMON;

#define NR_PRS_IDFT_OVERSAMP_FACTOR 1  // IDFT oversampling factor for NR PRS channel estimates in time domain, ALLOWED value 16x, and 1x is default(ie. IDFT size is frame_params->ofdm_symbol_size)
typedef struct {
  prs_config_t prs_cfg;
  int32_t reserved;
  prs_meas_t **prs_meas;
} NR_PRS_RESOURCE_t;

typedef struct {
  uint8_t NumPRSResources;
  NR_PRS_RESOURCE_t prs_resource[NR_MAX_PRS_RESOURCES_PER_SET];
} NR_UE_PRS;

#define NR_PDCCH_DEFS_NR_UE
#define NR_NBR_CORESET_ACT_BWP      3  // The number of CoreSets per BWP is limited to 3 (including initial CORESET: ControlResourceId 0)
#ifdef NR_PDCCH_DEFS_NR_UE

#define MAX_NR_DCI_DECODED_SLOT     10    // This value is not specified

#endif
typedef struct {
  int nb_search_space;
  fapi_nr_dl_config_dci_dl_pdu_rel15_t pdcch_config[FAPI_NR_MAX_SS];
} NR_UE_PDCCH_CONFIG;

#define NR_PSBCH_DMRS_LENGTH 297 // in mod symbols
#define NR_PSBCH_DMRS_LENGTH_DWORD 20 // ceil(2(QPSK)*NR_PBCH_DMRS_LENGTH/32)

#define PBCH_A 24
#define NR_SLSCH_RX_MAX 32 // max sl-NrOfHARQ-Processes-r16 per TS 38.321 S5.22.1.4
                           // TODO: for multi-peer reception this pool must be sized
                           // as num_peers * NR_MAX_SLSCH_HARQ_PROCESSES

#define NR_UE_PRACH_MAX_TX_SAMPLES 824064

typedef struct {
  bool active;
  int num_prach_slots;
  fapi_nr_ul_config_prach_pdu prach_pdu;
  /* Selected LUT row survives replacement; maximum body is 24576 * 8 samples. */
  c16_t waveform[196608];
  bool waveform_ready;
  int waveform_length;
  int prefix_length;
  int waveform_start;
  int32_t waveform_power;
  /* Immutable CP/repetition span; only permanent slot buffers are handed to the radio reorder queue. */
  c16_t tx_waveform[NR_UE_PRACH_MAX_TX_SAMPLES];
  uint32_t tx_waveform_length;
  bool tx_request_pending;
  bool tx_waveform_active;
  openair0_timestamp_t tx_waveform_timestamp;
  uint64_t tx_waveform_epoch;
} NR_UE_PRACH;

typedef struct {
  bool active;
  fapi_nr_dl_config_csiim_pdu_rel15_t csiim_config_pdu;
} NR_UE_CSI_IM;

typedef struct {
  bool active;
  fapi_nr_dl_config_csirs_pdu_rel15_t csirs_config_pdu;
} NR_UE_CSI_RS;

typedef struct {
  uint8_t csi_rs_generated_signal_bits;
  c16_t **csi_rs_generated_signal;
  bool csi_im_meas_computed;
  uint32_t interference_plus_noise_power;
} nr_csi_info_t;

typedef struct {
  bool active;
  fapi_nr_ul_config_srs_pdu srs_config_pdu;
} NR_UE_SRS;

typedef struct UE_NR_SCAN_INFO_s {
  /// 10 best amplitudes (linear) for each pss signals
  int32_t amp[3][10];
  /// 10 frequency offsets (kHz) corresponding to best amplitudes, with respect do minimum DL frequency in the band
  int32_t freq_offset_Hz[3][10];
} UE_NR_SCAN_INFO_t;

typedef struct {
  bool active;
  int band;
  uint64_t rf_frequency;
  int64_t rf_freq_offset;
  int numerology;
  int N_RB_DL;
  int ssb_start;
  int used_by_ue;
  NR_DL_FRAME_PARMS *fp;
} nrUE_cell_params_t;

typedef struct {
  pthread_mutex_t mread;
  pthread_cond_t cread; // signaled when the oldest client timestamp advances
  uint64_t *last_timestamp;
  c16_t **rxbuf;
  int sz;
  int grain;
  uint64_t last_ts;
  bool stopped; // protected by mread, wakes every client on an incomplete read
} read_data_t;

typedef struct {
  unsigned int nb_tx;
  unsigned int nb_rx;
  unsigned int att_tx;
  unsigned int att_rx;
  int max_rxgain;
  char *sdr_addrs;
  char *tx_subdev;
  char *rx_subdev;
  clock_source_t clock_source;
  clock_source_t time_source;
  double tune_offset;
  uint64_t if_frequency;
  int if_freq_offset;
  int nb_cells;
  nrUE_cell_params_t *cell;
  int nb_clients;
  read_data_t rd;
} nrUE_RU_params_t;

typedef struct UE_nr_rxtx_proc_s UE_nr_rxtx_proc_t;

/// FD-UE interface device, see executables/nr-ue-fd.h
typedef struct nr_ue_fd_ifdevice_s nr_ue_fd_ifdevice_t;

// forward declarations for PSSCH reusing PUSCH
struct NR_gNB_ULSCH_s;
struct NR_gNB_PUSCH_s;

/// Top-level PHY Data Structure for UE
/// Multi-layer PDSCH detector. MMSE is 0 so an unconfigured UE gets the default.
typedef enum {
  NR_PDSCH_RX_MMSE = 0, ///< linear MMSE, all layer counts and modulations
  NR_PDSCH_RX_ML, ///< 2-layer exact max-log ML for QPSK/16QAM/64QAM; MMSE otherwise
  NR_PDSCH_RX_LBEST, ///< 2-layer reduced-search near-ML up to 256QAM; MMSE for 3 and 4 layers
} nr_pdsch_mimo_rx_t;

/// Parses "mmse" | "ml" | "lbest"; returns -1 if unknown.
static inline int nr_pdsch_mimo_rx_from_str(const char *s)
{
  if (!strcmp(s, "mmse"))
    return NR_PDSCH_RX_MMSE;
  if (!strcmp(s, "ml"))
    return NR_PDSCH_RX_ML;
  if (!strcmp(s, "lbest"))
    return NR_PDSCH_RX_LBEST;
  return -1;
}

typedef struct PHY_VARS_NR_UE_s {
  /// \brief Module ID indicator for this instance
  uint8_t Mod_id;
  /// \brief Component carrier ID for this PHY instance
  uint8_t CC_id;
  /// \brief Mapping of CC_id antennas to cards
  openair0_rf_map_t rf_map;
  /// index of this UE among the clients of its RU (rf_map.card)
  int ru_client;
  /// \brief Indicator that UE should perform band scanning
  int UE_scan;
  /// \brief Indicator that UE should perform coarse scanning around carrier
  int UE_scan_carrier;
  /// \brief Indicator that UE should enable estimation and compensation of frequency offset
  int UE_fo_compensation;
  /// IF frequency for RF
  uint64_t if_freq;
  /// UL IF frequency offset for RF
  int if_freq_off;
  /// \brief Indicator that UE is synchronized to a gNB
  int is_synchronized;
  /// \brief Indicator that UE is synchronized to a SyncRef UE on Sidelink
  int is_synchronized_sl;
  /// \brief Target gNB Nid_cell when UE is resynchronizing
  int target_Nid_cell;
  /// \brief Indicator that UE is an SynchRef UE
  int sync_ref;
  /// Data structure for UE process scheduling
  UE_nr_proc_t proc;
  /// Flag to indicate the UE shouldn't do timing correction at all
  int no_timing_correction;
  /// \brief Total gain of the TX chain (16-bit baseband I/Q to antenna)
  uint32_t tx_total_gain_dB;
  /// \brief Total gain of the RX chain (antenna to baseband I/Q) This is a function of rx_gain_mode (and the corresponding gain) and the rx_gain of the card.
  uint32_t rx_total_gain_dB;
  /// \brief Total gains with maximum RF gain stage (ExpressMIMO2/Lime)
  uint32_t rx_gain_max[4];
  /// \brief Total gains with medium RF gain stage (ExpressMIMO2/Lime)
  uint32_t rx_gain_med[4];
  /// \brief Total gains with bypassed RF gain stage (ExpressMIMO2/Lime)
  uint32_t rx_gain_byp[4];
  /// \brief Current transmit power
  int16_t tx_power_dBm[NR_MAX_SLOTS_PER_FRAME];
  /// \brief Total number of REs in current transmission
  int tx_total_RE[NR_MAX_SLOTS_PER_FRAME];
  /// \brief Maximum transmit power
  int8_t tx_power_max_dBm;
  /// \brief Number of gNB seen by UE
  uint8_t n_connected_gNB;
  /// \brief indicator that Handover procedure has been initiated
  uint8_t ho_initiated;
  /// \brief indicator that Handover procedure has been triggered
  uint8_t ho_triggered;
  /// threshold for false dci detection
  int dci_thres;
  /// \brief Measurement variables.
  PHY_NR_MEASUREMENTS measurements;
  NR_DL_FRAME_PARMS  frame_parms;
  /// \brief Frame parame before ho used to recover if ho fails.
  NR_DL_FRAME_PARMS  frame_parms_before_ho;
  NR_UE_COMMON    common_vars;

  nr_ue_if_module_t *if_inst;
  bool received_config_request;
  fapi_nr_config_request_t nrUE_config;
  nr_synch_request_t synch_request;

  NR_UE_PRACH *prach_vars[NUMBER_OF_CONNECTED_gNB_MAX];
  nr_prach_lut_t *prach_lut;
  nr_prach_lut_config_t prach_lut_config;
  bool prach_lut_initialized;
  /* Final shutdown only; protected by the MAC if_mutex. */
  bool prach_lut_stopped;
  nr_prach_preparation_t prach_preparation;
  NR_UE_PRS *prs_vars[NR_MAX_PRS_COMB_SIZE];
  uint8_t prs_active_gNBs;
  NR_DL_UE_HARQ_t dl_harq_processes[2][NR_MAX_HARQ_PROCESSES];
  NR_UL_UE_HARQ_t ul_harq_processes[NR_MAX_HARQ_PROCESSES];
  NR_UL_UE_HARQ_t sl_harq_processes[NR_MAX_HARQ_PROCESSES];

  // Scrambling IDs used in PUSCH DMRS
  c16_t X_u[64][839];

  // flag to activate PRB based averaging of channel estimates
  // when off, defaults to frequency domain interpolation
  int chest_freq;
  int chest_time;

  UE_NR_SCAN_INFO_t scan_info[NB_BANDS_MAX];

  /// \brief ?.
  /// - first index: gNB [0..NUMBER_OF_CONNECTED_gNB_MAX[ (hard coded)
  uint32_t total_TBS[NUMBER_OF_CONNECTED_gNB_MAX];
  /// \brief ?.
  /// - first index: gNB [0..NUMBER_OF_CONNECTED_gNB_MAX[ (hard coded)
  uint32_t total_TBS_last[NUMBER_OF_CONNECTED_gNB_MAX];
  /// \brief ?.
  /// - first index: gNB [0..NUMBER_OF_CONNECTED_gNB_MAX[ (hard coded)
  uint32_t bitrate[NUMBER_OF_CONNECTED_gNB_MAX];
  /// \brief ?.
  /// - first index: gNB [0..NUMBER_OF_CONNECTED_gNB_MAX[ (hard coded)
  uint32_t total_received_bits[NUMBER_OF_CONNECTED_gNB_MAX];
  int dlsch_errors[NUMBER_OF_CONNECTED_gNB_MAX];
  int dlsch_errors_last[NUMBER_OF_CONNECTED_gNB_MAX];
  int dlsch_received[NUMBER_OF_CONNECTED_gNB_MAX];
  int dlsch_received_last[NUMBER_OF_CONNECTED_gNB_MAX];
  int dlsch_fer[NUMBER_OF_CONNECTED_gNB_MAX];
  /// temporary offset during cell search prior to MIB decoding
  int ssb_offset;
  uint16_t symbol_offset; /// offset in terms of symbols for detected ssb in sync
  int rx_offset;      /// Timing offset
  /* Serial managed-PBCH state: a failed committed-serving CRC allows a
   * qualified alternate one decode opportunity until a decode succeeds or
   * the initial-sync lifecycle restarts. */
  bool managed_serving_pbch_failed;
  int64_t max_pos_iir; /// Timing offset IIR filter
  int max_pos_acc; /// Timing offset accumuluated error for PI filter

  double initial_fo; /// initial frequency offset provided by the user
  int cont_fo_comp; /// flag enabling the continuous frequency offset estimation and compensation
  double freq_offset; /// currently compensated DL frequency offset (without dl_Doppler_shift)
  double freq_off_acc; /// accumulated DL frequency error (for PI controller)
  double dl_Doppler_shift; /// calculated DL Doppler shift
  double ul_Doppler_shift; /// calculated UL Doppler shift
  int disable_blind_search; /// flag disabling the blind search for UE searches by neighboring cells

  /// Timing Advance updates variables
  /// Timing advance update computed from the TA command signalled from gNB
  int timing_advance; /// corresponds to N_TA
  /// Applied sample-stream correction, including residual NTN, N_TA_offset and drift adjustments.
  int tx_stream_timing_adjustment;
  /// Previous-boundary residue, excluding a newly captured ordinary command.
  bool tx_timing_adjustment_pending;
  int timing_advance_ntn; /// corresponds to N_common_TA_adj + N_UE_TA_adj
  position_t position; /// configured UE position in ECEF coordinates, in metres
  int N_TA_offset; ///timing offset used in TDD
  int ta_frame;
  int ta_slot;
  int ta_command;
  /// Relative commands are consumed by RX; RAR commands are consumed by the ordered TX prefix.
  fapi_nr_ta_command_pdu rar_ta_command;

  /// Flag to initialize averaging of PHY measurements
  int init_averaging;

  /// sinr_effective used for CQI calulcation
  double sinr_eff;

  /// N0 (used for abstraction)
  double N0;

  /// NR LDPC coding related
  nrLDPC_coding_interface_t nrLDPC_coding_interface;
  uint8_t max_ldpc_iterations;

  /// CSI variables
  nr_csi_info_t *nr_csi_info;

  // TODO: move this out of phy
  time_stats_t ue_ul_indication_stats;
  nr_ue_phy_cpu_stat_t phy_cpu_stats;

  /// Phase precompensation flag
  bool no_phase_pre_comp;

  /// multi-layer PDSCH receiver (nr-uesoftmodem --pdsch-mimo-receiver, nr_dlsim -E)
  nr_pdsch_mimo_rx_t pdsch_mimo_rx;

  void* scopeData;
  // Pointers to hold PDSCH data only for phy simulators
  void *phy_sim_rxdataF;
  void *phy_sim_pdsch_llr;
  void *phy_sim_pdsch_rxdataF_ext;
  void *phy_sim_pdsch_rxdataF_comp;
  void *phy_sim_pdsch_dl_ch_estimates;
  void *phy_sim_pdsch_dl_ch_estimates_ext;
  uint8_t *phy_sim_dlsch_b;
  uint8_t *phy_sim_test_buf;

  dynamic_barrier_t process_slot_tx_barriers[NUM_PROCESS_SLOT_TX_BARRIERS];
  // Accessed atomically; counts every TX job return, including cancelled work.
  uint64_t tx_jobs_completed;

  // Gain change required for automation RX gain change
  int adjust_rxgain;

  /// FD-UE interface device; NULL: FFT/IFFT on the radio's samples
  nr_ue_fd_ifdevice_t *fd_ifdevice;

  // Sidelink parameters
  sl_nr_sidelink_mode_t sl_mode;
  sl_nr_ue_phy_params_t SL_UE_PHY_PARAMS;
  int max_nb_slsch;
  // we use the gNB ULSCH context for SLSCH reception
  struct NR_gNB_ULSCH_s *slsch;
  /// PSSCH demodulation scratch, one per DL actor as for the PDSCH
  int pssch_num_actors;
  struct NR_gNB_PUSCH_s *pssch_vars;
  /// PSSCH signal detection threshold
  int pssch_thres;
  // PUCCH0 Look-up table for cyclic-shifts (used by PSFCH reception)
  NR_PUCCH0_LUT_t pucch0_lut;
  pthread_t main_thread;
  pthread_t stat_thread;
  // Per-DL-actor pre-allocated PDSCH scratch buffers (one set per actor to avoid races)
  struct pdsch_scratch_s {
    // 1-symbol-wide: channel compensation writes into these and LLR+demapping consumes
    // them within the same nr_rx_pdsch() call, so no per-symbol slot-wide storage is kept.
    c16_t   *rxdataF_comp;          // [max_layers][pdsch_buf_size_max]
    c16_t   *dl_ch_mag;             // [max_layers][pdsch_buf_size_max]
    c16_t   *dl_ch_magb;            // [max_layers][pdsch_buf_size_max]
    c16_t   *dl_ch_magr;            // [max_layers][pdsch_buf_size_max]
    c16_t   *rho_dl;                // [max_layers*max_layers][pdsch_buf_size_max], allocated when more than one layer is possible
    int32_t *pdsch_dl_ch_estimates; // [nb_antennas_rx*NR_MAX_NB_LAYERS][pdsch_est_size]
    int16_t *llr[2];               // [2 codewords][llr_buf_max]
#ifdef LDPC_CUDA
    // gpu mapped version (gpuHostGetDevicePointer), typically the same for Jetson/GH/GB
    int16_t *llr_dev[2];
#endif
    uint32_t pdsch_buf_size_max;
    uint32_t pdsch_est_size;
    uint32_t llr_buf_max;
    // SI, RA and paging decoding must not overwrite the ordinary DL HARQ history or soft buffers.
    NR_DL_UE_HARQ_t common_harq[2];
  } *pdsch_scratch;
  int pdsch_num_actors;
} PHY_VARS_NR_UE;
typedef struct pdsch_scratch_s pdsch_scratch_t;

typedef struct UE_nr_rxtx_proc_s {
  openair0_timestamp_t timestamp_tx;
  /// MAC sample shift used to construct this job's immutable radio timestamp.
  int tx_mac_stream_adjustment;
  /// Immutable flight diagnostic identity, incremented after receive realignment.
  uint64_t flight_sync_epoch;
  int gNB_id;
  /// NR slot index within frame_tx [0 .. slots_per_frame - 1] to act upon for transmission
  int nr_slot_tx;
  int rx_slot_type;
  /// NR slot index within frame_rx [0 .. slots_per_frame - 1] to act upon for transmission
  int nr_slot_rx;
  int tx_slot_type;
  /// frame to act upon for transmission
  int frame_tx;
  /// frame to act upon for reception
  int frame_rx;
  /// hyper frame number to act upon for transmission
  int hfn_tx;
  /// hyper frame number to act upon for reception
  int hfn_rx;
  /// Immutable gain context for the RX samples processed by this work item.
  radio_gain_sample_context_t rx_gain_context;
} UE_nr_rxtx_proc_t;

/* The fallback is intentionally supplied by the caller: this header remains
 * independent of the mutable radio configuration and preserves the old
 * conversion when sample context is absent. */
static inline bool nr_ue_sample_gain(const UE_nr_rxtx_proc_t *proc, double fallback_gain_db, double *rx_gain_db)
{
  if (!proc->rx_gain_context.present) {
    *rx_gain_db = fallback_gain_db;
    return true;
  }
  if (!radio_gain_sample_measurement_valid(&proc->rx_gain_context))
    return false;
  *rx_gain_db = proc->rx_gain_context.rx_gain_db;
  return true;
}

/* This bounded observation avoids an unbounded retry in a PHY hot path. It is
 * not a publication lock: a newer context can still arrive after it returns. */
#define NR_UE_GAIN_GENERATION_ATTEMPTS 2U
static inline bool nr_ue_gain_generation_current(PHY_NR_MEASUREMENTS *measurements, const UE_nr_rxtx_proc_t *proc)
{
  if (!proc->rx_gain_context.present)
    return true;

  const uint64_t generation = proc->rx_gain_context.generation;
  for (unsigned int attempt = 0; attempt < NR_UE_GAIN_GENERATION_ATTEMPTS; ++attempt) {
    uint64_t observed = __atomic_load_n(&measurements->latest_rx_gain_generation, __ATOMIC_ACQUIRE);
    if (observed >= generation)
      return proc->rx_gain_context.valid && observed == generation;
    if (__atomic_compare_exchange_n(&measurements->latest_rx_gain_generation,
                                    &observed,
                                    generation,
                                    false,
                                    __ATOMIC_ACQ_REL,
                                    __ATOMIC_ACQUIRE))
      return proc->rx_gain_context.valid;
  }
  return false;
}

#define NR_UE_NOISE_SNAPSHOT_ATTEMPTS 3U
/* The sole serial PBCH writer publishes an even sequence only after all
 * payload fields are visible. Readers make a bounded coherent copy. */
static inline void nr_ue_noise_snapshot_publish(PHY_NR_MEASUREMENTS *measurements,
                                                uint64_t generation,
                                                unsigned int n0_power_avg,
                                                bool valid)
{
  const uint32_t sequence = __atomic_load_n(&measurements->n0_power_avg_snapshot_sequence, __ATOMIC_SEQ_CST);
  __atomic_store_n(&measurements->n0_power_avg_snapshot_sequence, sequence + 1, __ATOMIC_SEQ_CST);
  __atomic_store_n(&measurements->n0_power_avg_snapshot_generation, generation, __ATOMIC_SEQ_CST);
  __atomic_store_n(&measurements->n0_power_avg_snapshot, n0_power_avg, __ATOMIC_SEQ_CST);
  __atomic_store_n(&measurements->n0_power_avg_snapshot_valid, valid, __ATOMIC_SEQ_CST);
  __atomic_store_n(&measurements->n0_power_avg_snapshot_sequence, sequence + 2, __ATOMIC_SEQ_CST);
}

static inline bool nr_ue_noise_snapshot_load(const PHY_NR_MEASUREMENTS *measurements, nr_ue_noise_snapshot_t *snapshot)
{
  for (unsigned int attempt = 0; attempt < NR_UE_NOISE_SNAPSHOT_ATTEMPTS; ++attempt) {
    const uint32_t sequence_start = __atomic_load_n(&measurements->n0_power_avg_snapshot_sequence, __ATOMIC_SEQ_CST);
    if (sequence_start & 1)
      continue;

    const uint64_t generation = __atomic_load_n(&measurements->n0_power_avg_snapshot_generation, __ATOMIC_SEQ_CST);
    const unsigned int n0_power_avg = __atomic_load_n(&measurements->n0_power_avg_snapshot, __ATOMIC_SEQ_CST);
    const bool valid = __atomic_load_n(&measurements->n0_power_avg_snapshot_valid, __ATOMIC_SEQ_CST);
    const uint32_t sequence_end = __atomic_load_n(&measurements->n0_power_avg_snapshot_sequence, __ATOMIC_SEQ_CST);
    if (sequence_start == sequence_end && !(sequence_end & 1)) {
      *snapshot = (nr_ue_noise_snapshot_t){.generation = generation, .n0_power_avg = n0_power_avg, .valid = valid};
      return true;
    }
  }
  return false;
}

typedef struct {
  bool cell_detected;
  int rx_offset;
  int frame_number;
} nr_initial_sync_t;

typedef struct {
  nr_gscn_info_t gscnInfo;
  int foFlag;
  int targetNidCell;
  c16_t **rxdata;
  int rxdata_sz;
  NR_DL_FRAME_PARMS *fp;
  UE_nr_rxtx_proc_t *proc;
  int halfFrameBit;
  int symbolOffset;
  int ssbIndex;
  int ssbOffset;
  int nidCell;
  int freqOffset;
  nr_initial_sync_t syncRes;
  fapiPbch_t pbchResult;
  int pssCorrPeakPower;
  int pssCorrAvgPower;
  int adjust_rxgain;
  task_ans_t *ans;
} nr_ue_ssb_scan_t;

typedef struct {
  bool success;
  int pos;
  int nid2;
  int freq_offset; // PSS frequency offset estimate
  int peak; // PSS correlation peak power
  int avg; // PSS correlation average power
} pss_detection_result_t;

typedef struct {
  bool success;
  int nid_cell; // detected PCI
  int freq_offset; // SSS frequency offset estimate
  int phase; // SSS phase
} sss_detection_result_t;

// Common SSB search parameters - used by both initial sync and neighbor cell search
typedef struct {
  uint64_t dl_CarrierFreq;
  uint sampling_rate;
  int slots_per_frame;
  int slots_per_subframe;
  int numerology_index;
  int ofdm_symbol_size;
  uint ofdm_offset_divisor;
  int nb_antennas_rx;
  int symbols_per_slot;
  int N_RB_DL;
  uint32_t rxdata_size;
  c16_t **rxdata;
  int nb_prefix_samples;
  int nb_prefix_samples0;
  int ssb_start_subcarrier;
  int subcarrier_spacing;
  int samples_per_slot_wCP;
  int target_nid_cell; // -1 for blind search, specific PCI for targeted search
  const uint16_t *exclude_nid_cells; // PCIs to exclude (serving cell + already discovered neighboring cells)
  int num_exclude_nid_cells; // Number of PCIs in exclude_nid_cells array
  bool apply_freq_offset; // whether to compensate frequency offset
  bool fo_flag; // frequency offset estimation flag for pss_synchro_nr()
  void *rxdataF; // Pre-allocated rxdataF buffer
  void *pssTime; // Pre-generated PSS time sequences
  // Output parameters
  pss_detection_result_t pss_res;
  sss_detection_result_t sss_res;
} nr_ssb_search_params_t;

typedef struct nr_phy_data_tx_s {
  NR_UE_ULSCH_t ulsch;
  NR_UE_PUCCH pucch_vars;
  NR_UE_SRS srs_vars;
  /// Runtime stream jobs handle PRACH before releasing the following TX prefix.
  bool prach_handled;

  // Sidelink Rx action decided by MAC
  sl_nr_tx_config_type_enum_t sl_tx_action;
  sl_nr_tx_config_psbch_pdu_t psbch_vars;
  sl_nr_tx_config_pscch_pssch_pdu_t nr_sl_pssch_pscch_pdu;
  uint32_t pscch_Nid;
} nr_phy_data_tx_t;

typedef struct nr_phy_data_s {
  NR_UE_PDCCH_CONFIG phy_pdcch_config;
  fapi_nr_dl_config_dlsch_pdu_rel15_t dlsch_config;
  NR_UE_DLSCH_t dlsch[2];
  int n_dlsch_codewords;
  // Sidelink Rx action decided by MAC
  sl_nr_rx_config_type_enum_t sl_rx_action;
  uint64_t sl_sci1_payload;
  uint16_t sl_sci1_payload_len;
  uint16_t sl_sci1_subchannel;
  sl_nr_rx_config_pscch_pdu_t nr_sl_pscch_pdu;
  sl_nr_rx_config_pssch_sci_pdu_t nr_sl_pssch_sci_pdu;
  sl_nr_rx_config_pssch_pdu_t nr_sl_pssch_pdu;
  sl_nr_tx_rx_config_psfch_pdu_t *psfch_pdu_list;
  uint8_t num_psfch_pdus;

  int num_csirs;
  NR_UE_CSI_RS csirs_vars[MAX_CSI_RES_SLOT];
  NR_UE_CSI_IM csiim_vars;
} nr_phy_data_t;

enum stream_status_e { STREAM_STATUS_UNSYNC, STREAM_STATUS_SYNCING, STREAM_STATUS_SYNCED};
/* this structure is used to pass both UE phy vars and
 * proc to the function UE_thread_rxn_txnp4
 */
typedef struct nr_rxtx_thread_data_s {
  UE_nr_rxtx_proc_t proc;
  PHY_VARS_NR_UE *UE;
  int writeBlockSize;
  int relative_ta_delta; /// Relative TA captured two TX slots before its effective sample boundary.
  int relative_ta_command; /// Signed internal command captured for application evidence.
  bool relative_ta_command_valid;
  nr_phy_data_t phy_data;
  dynamic_barrier_t* next_barrier;
  Actor_t *ul_actors;
  nr_ue_tx_deadline_anchor_t tx_deadline_anchor;
  uint64_t tx_deadline_monotonic_ns;
  int tx_deadline_error_code;
  bool tx_deadline_valid;
} nr_rxtx_thread_data_t;

typedef struct LDPCDecode_ue_s {
  PHY_VARS_NR_UE *phy_vars_ue;
  NR_DL_UE_HARQ_t *harq_process;
  t_nrLDPC_dec_params decoderParms;
  NR_UE_DLSCH_t *dlsch;
  short* dlsch_llr;
  int dlsch_id;
  int rv_index;
  int E;
  int Kc;
  int Qm;
  int Kr_bytes;
  int segment_r;
  int r_offset;
  int offset;
  int Tbslbrm;
  int decodeIterations;
  time_stats_t ts_ldpc_decode;
  task_ans_t *ans;
} ldpcDecode_ue_t;

static inline void start_meas_nr_ue_phy(PHY_VARS_NR_UE *ue, int meas_index) {
  start_meas(&ue->phy_cpu_stats.cpu_time_stats[meas_index]);
}

static inline void stop_meas_nr_ue_phy(PHY_VARS_NR_UE *ue, int meas_index) {
  stop_meas(&ue->phy_cpu_stats.cpu_time_stats[meas_index]);
}

#endif
