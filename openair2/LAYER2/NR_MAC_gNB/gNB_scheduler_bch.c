/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*!
 * \brief procedures related to gNB for the BCH transport channel
 */

#include "assertions.h"
#include "nr_mac_gNB.h"
#include "mac_proto.h"
#include "common/utils/LOG/log.h"
#include "UTIL/OPT/opt.h"
#include "common/utils/bits.h"
#include "common/utils/nr/nr_common.h"

#define ENABLE_MAC_PAYLOAD_DEBUG

#include "common/ran_context.h"

#include "executables/softmodem-common.h"

static void schedule_ssb(frame_t frame,
                         slot_t slot,
                         NR_ServingCellConfigCommon_t *scc,
                         nfapi_nr_dl_tti_request_body_t *dl_req,
                         int i_ssb,
                         int beam_index,
                         uint8_t scoffset,
                         uint16_t offset_pointa,
                         uint32_t payload,
                         uint16_t stream_idx)
{
  nfapi_nr_dl_tti_request_pdu_t *dl_config_pdu = &dl_req->dl_tti_pdu_list[dl_req->nPDUs];
  memset((void *) dl_config_pdu, 0, sizeof(nfapi_nr_dl_tti_request_pdu_t));
  dl_config_pdu->PDUType = NFAPI_NR_DL_TTI_SSB_PDU_TYPE;
  dl_config_pdu->PDUSize = 2 + sizeof(nfapi_nr_dl_tti_ssb_pdu_rel15_t);

  AssertFatal(scc->physCellId != NULL,"ServingCellConfigCommon->physCellId is null\n");
  AssertFatal(*scc->physCellId < 1008 && *scc->physCellId >=0, "5G physicall cell id out of range: %ld\n", *scc->physCellId);
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.PhysCellId = *scc->physCellId;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.BetaPss = 0;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.SsbBlockIndex = i_ssb;
  AssertFatal(scc->downlinkConfigCommon,"scc->downlinkConfigCommonL is null\n");
  AssertFatal(scc->downlinkConfigCommon->frequencyInfoDL,"scc->downlinkConfigCommon->frequencyInfoDL is null\n");
  AssertFatal(scc->downlinkConfigCommon->frequencyInfoDL->absoluteFrequencySSB,
              "scc->downlinkConfigCommon->frequencyInfoDL->absoluteFrequencySSB is null\n");
  AssertFatal(scc->downlinkConfigCommon->frequencyInfoDL->frequencyBandList.list.count == 1,
              "Frequency Band list does not have 1 element (%d)\n",
              scc->downlinkConfigCommon->frequencyInfoDL->frequencyBandList.list.count);
  AssertFatal(scc->ssbSubcarrierSpacing,"ssbSubcarrierSpacing is null\n");
  AssertFatal(scc->downlinkConfigCommon->frequencyInfoDL->frequencyBandList.list.array[0], "band is null\n");

  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.SsbSubcarrierOffset = scoffset; //kSSB
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.ssbOffsetPointA = offset_pointa;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.bchPayloadFlag = 1;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.bchPayload = payload;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.precoding_and_beamforming.num_prgs = 1;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.precoding_and_beamforming.prg_size = 20; //SSB is always 20RBs
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.precoding_and_beamforming.dig_bf_interfaces = 1;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.precoding_and_beamforming.prgs_list[0].pm_idx = 0;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.precoding_and_beamforming.prgs_list[0].dig_bf_interface_list[0].beam_idx = beam_index;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.param_v4.spatialStreamIndexPresent = 1;
  dl_config_pdu->ssb_pdu.ssb_pdu_rel15.param_v4.spatialStreamIndex = stream_idx;
  dl_req->nPDUs++;

  LOG_D(NR_MAC,"Scheduling ssb %d at frame %d and slot %d\n", i_ssb, frame, slot);
}

static void fill_ssb_vrb_map(NR_COMMON_channels_t *cc,
                             int rbStart,
                             int ssb_subcarrier_offset,
                             uint16_t symStart,
                             int CC_id,
                             int beam)
{
  AssertFatal(*cc->ServingCellConfigCommon->ssbSubcarrierSpacing !=
              NR_SubcarrierSpacing_kHz240,
              "240kHZ subcarrier won't work with current VRB map because a single SSB might be across 2 slots\n");

  uint16_t *vrb_map = cc[CC_id].vrb_map[beam];
  const int extra_prb = ssb_subcarrier_offset > 0;
  for (int rb = 0; rb < 20 + extra_prb; rb++)
    vrb_map[rbStart + rb] |= SL_to_bitmap(symStart % NR_SYMBOLS_PER_SLOT, 4);
}

static int encode_mib(NR_BCCH_BCH_Message_t *mib, frame_t frame, uint8_t *buffer, int buf_size)
{
  int encode_size = 3;
  AssertFatal(buf_size >= encode_size, "buffer of size %d too small, need 3 bytes\n", buf_size);
  int encoded = encode_MIB_NR(mib, frame, buffer, encode_size);
  DevAssert(encoded == encode_size);
  return encode_size;
}

bool is_ssb_configured(const NR_ServingCellConfigCommon_t *scc, int ssb_index)
{
  const BIT_STRING_t *shortBitmap = &scc->ssb_PositionsInBurst->choice.shortBitmap;
  const BIT_STRING_t *mediumBitmap = &scc->ssb_PositionsInBurst->choice.mediumBitmap;
  const BIT_STRING_t *longBitmap = &scc->ssb_PositionsInBurst->choice.longBitmap;

  int pos = 0;
  switch (scc->ssb_PositionsInBurst->present) {
    case NR_ServingCellConfigCommon__ssb_PositionsInBurst_PR_shortBitmap:
      pos = shortBitmap->buf[0] >> (7 - ssb_index);
      break;
    case NR_ServingCellConfigCommon__ssb_PositionsInBurst_PR_mediumBitmap:
      pos = mediumBitmap->buf[0] >> (7 - ssb_index);
      break;
    case NR_ServingCellConfigCommon__ssb_PositionsInBurst_PR_longBitmap:
      pos = longBitmap->buf[ssb_index / 8] >> (7 - (ssb_index % 8));
      break;
    default:
      AssertFatal(false, "Invalid SSB configuration\n");
  }
  return pos & 0x01;
}

void schedule_nr_mib(nr_cell_sched_t *cell, frame_t frameP, slot_t slotP, nfapi_nr_dl_tti_request_t *DL_req)
{
  /* already mutex protected: held in gNB_dlsch_ulsch_scheduler() */
  nfapi_nr_dl_tti_request_body_t *dl_req;

  // This was on a loop for MAX_NUM_CCs, make sure to call this function for all cells
  NR_COMMON_channels_t *cc = &cell->common_channels;
  const NR_MIB_t *mib = cc->mib->message.choice.mib;
  NR_ServingCellConfigCommon_t *scc = cc->ServingCellConfigCommon;
  const int slots_per_frame = cell->frame_structure.numb_slots_frame;
  dl_req = &DL_req->dl_tti_request_body;

  // get MIB every 8 frames
  if(((slotP == 0) && (frameP & 7) == 0) ||
     cell->first_MIB) {
    int mib_sdu_length = encode_mib(cc->mib, frameP, cc->MIB_pdu, sizeof(cc->MIB_pdu));

    // flag to avoid sending an empty MIB in the first frames of execution since gNB doesn't get at the beginning in frame 0 slot 0
    cell->first_MIB = false;

    LOG_D(MAC,
          "[gNB] Frame %d : MIB->BCH Received %d bytes\n",
          frameP,
          mib_sdu_length);
  }

  uint32_t mib_pdu = (*(uint32_t *)cc->MIB_pdu) & ((1 << 24) - 1);
  int8_t ssb_period = *scc->ssb_periodicityServingCell;
  uint8_t ssb_frame_periodicity = 1;  // every how many frames SSB are generated

  if (ssb_period > 1) // 0 is every half frame
    ssb_frame_periodicity = 1 << (ssb_period -1);

  if (!(frameP % ssb_frame_periodicity) && ((slotP < (slots_per_frame >> 1)) || (ssb_period == 0))) {
    // schedule SSB only for given frames according to SSB periodicity
    // and in first half frame unless periodicity of 5ms
    int rel_slot;
    if (ssb_period == 0) // scheduling every half frame
      rel_slot = slotP % (slots_per_frame >> 1);
    else
      rel_slot = slotP;

    NR_SubcarrierSpacing_t scs = *scc->ssbSubcarrierSpacing;
    const long band = *scc->downlinkConfigCommon->frequencyInfoDL->frequencyBandList.list.array[0];
    const int bw = scc->downlinkConfigCommon->frequencyInfoDL->scs_SpecificCarrierList.list.array[0]->carrierBandwidth;
    const uint16_t offset_pointa = cell->ssb_OffsetPointA;
    uint8_t ssbSubcarrierOffset = cell->ssb_SubcarrierOffset;
    const int L_max = get_max_ssbs(scc);
    const frequency_range_t frequency_range = scc->ssb_PositionsInBurst->present == 3 ? FR2 : FR1;
    const int prb_offset = frequency_range == FR1 ? offset_pointa >> scs : offset_pointa >> (scs - 2);
    for (int i_ssb = 0; i_ssb < L_max; i_ssb++) {
      if (is_ssb_configured(scc, i_ssb)) {
        uint16_t ssb_start_symbol = get_ssb_start_symbol(band, scs, i_ssb);
        // if start symbol is in current slot, schedule current SSB, fill VRB map and call get_type0_PDCCH_CSS_config_parameters
        if ((ssb_start_symbol / NR_SYMBOLS_PER_SLOT) == rel_slot) {
          NR_beam_alloc_t beam = beam_allocation_procedure(&cell->beam_info,
                                                           frameP,
                                                           slotP,
                                                           get_beam_from_ssbidx(cell, i_ssb),
                                                           slots_per_frame);
          AssertFatal(beam.idx >= 0, "Cannot allocate SSB %d in any available beam\n", i_ssb);
          const uint16_t alloc_beam_idx = get_allocated_beam(&cell->beam_info, frameP, slotP, slots_per_frame, beam.idx);
          const uint16_t fapi_beam = convert_to_fapi_beam(alloc_beam_idx, &cell->beam_info);
          schedule_ssb(frameP,
                       slotP,
                       scc,
                       dl_req,
                       i_ssb,
                       fapi_beam,
                       ssbSubcarrierOffset,
                       offset_pointa,
                       mib_pdu,
                       cell->radio_config.spatial_stream_index[beam.idx]);
          fill_ssb_vrb_map(cc, prb_offset, ssbSubcarrierOffset, ssb_start_symbol, 0, beam.idx);
          if (IS_SA_MODE(get_softmodem_params())) {
            get_type0_PDCCH_CSS_config_parameters(&cell->type0_PDCCH_CSS_config[i_ssb],
                                                  frameP,
                                                  mib,
                                                  slots_per_frame,
                                                  ssbSubcarrierOffset,
                                                  ssb_start_symbol,
                                                  scs,
                                                  frequency_range,
                                                  band,
                                                  bw,
                                                  i_ssb,
                                                  ssb_frame_periodicity,
                                                  prb_offset);
            cell->type0_PDCCH_CSS_config[i_ssb].active = true;
          }
        }
      }
    }
  }
}

static NR_sched_pdsch_t allocate_sib1(nr_cell_sched_t *cell,
                                      NR_sched_pdcch_t *pdcch,
                                      NR_Type0_PDCCH_CSS_config_t *type0_PDCCH_CSS_config,
                                      int aggregation_level,
                                      int cce_index,
                                      int time_domain_allocation,
                                      NR_tda_info_t *tda_info,
                                      int beam,
                                      uint16_t num_total_bytes)
{
  NR_COMMON_channels_t *cc = &cell->common_channels;
  NR_ServingCellConfigCommon_t *scc = cc->ServingCellConfigCommon;
  NR_pdsch_dmrs_t dmrs_parms = get_dl_dmrs_params(scc, NULL, tda_info, 1);
  const uint16_t *sidx = cell->radio_config.spatial_stream_index;
  NR_sched_pdsch_t pdsch = {
      .bwp_info = get_pdsch_bwp_start_size(cell, NULL),
      .time_domain_allocation = time_domain_allocation,
      .dmrs_parms = dmrs_parms,
      .tda_info = *tda_info,
      .nrOfLayers = 1,
      .pm_index = 0,
      .mcs = 0, // starting from mcs 0
      // no of layers 1 and pmi 0 gives only one log antenna port
      .ant_port_idx = {.numSpatialStreamIndices = 1, .spatialStreamIndices[0] = sidx[beam]},
  };

  uint16_t *vrb_map = cc->vrb_map[beam];
  bool success = update_rb_mcs_tbs(&pdsch, num_total_bytes, vrb_map);
  if (success) {
    // Mark the corresponding RBs as used
    fill_pdcch_vrb_map(cell, pdcch, cce_index, aggregation_level, beam);
    for (int rb = 0; rb < pdsch.rbSize; rb++)
      vrb_map[pdsch.bwp_info.bwpStart + pdsch.rbStart + rb] |= SL_to_bitmap(tda_info->startSymbolIndex, tda_info->nrOfSymbols);
  } else {
    pdsch.tb_size = 0; // to signal we couldn't allocate TBS
    pdsch.time_domain_allocation = -1;
  }

  return pdsch;
}

static void nr_fill_nfapi_dl_SIB_pdu( nr_cell_sched_t *cell,
                                     NR_sched_pdsch_t *pdsch,
                                     NR_sched_pdcch_t *pdcch,
                                     NR_SearchSpace_t *search_space,
                                     NR_ControlResourceSet_t *coreset,
                                     int aggregation_level,
                                     int cce_index,
                                     nfapi_nr_dl_tti_request_body_t *dl_req,
                                     int pdu_index,
                                     bool is_sib1,
                                     int beam_index)
{
  NR_COMMON_channels_t *cc = &cell->common_channels;
  NR_ServingCellConfigCommon_t *scc = cc->ServingCellConfigCommon;

  nfapi_nr_dl_tti_request_pdu_t *dl_tti_pdcch_pdu = &dl_req->dl_tti_pdu_list[dl_req->nPDUs];
  memset(dl_tti_pdcch_pdu, 0, sizeof(*dl_tti_pdcch_pdu));
  dl_tti_pdcch_pdu->PDUType = NFAPI_NR_DL_TTI_PDCCH_PDU_TYPE;
  dl_tti_pdcch_pdu->PDUSize = (uint16_t)(4+sizeof(nfapi_nr_dl_tti_pdcch_pdu));
  dl_req->nPDUs += 1;
  nfapi_nr_dl_tti_pdcch_pdu_rel15_t *pdcch_pdu_rel15 = &dl_tti_pdcch_pdu->pdcch_pdu.pdcch_pdu_rel15;
  nr_configure_pdcch(pdcch_pdu_rel15, coreset, pdcch);

  nfapi_nr_dl_tti_request_pdu_t *dl_tti_pdsch_pdu = &dl_req->dl_tti_pdu_list[dl_req->nPDUs];
  memset(dl_tti_pdsch_pdu, 0, sizeof(*dl_tti_pdcch_pdu));
  dl_tti_pdsch_pdu->PDUType = NFAPI_NR_DL_TTI_PDSCH_PDU_TYPE;
  dl_tti_pdsch_pdu->PDUSize = (uint16_t)(4+sizeof(nfapi_nr_dl_tti_pdsch_pdu));
  dl_req->nPDUs += 1;

  const uint16_t fapi_beam = convert_to_fapi_beam(beam_index, &cell->beam_info);
  nfapi_nr_dl_tti_pdsch_pdu_rel15_t *pdsch_pdu_rel15 =
      prepare_pdsch_pdu(dl_tti_pdsch_pdu, cell, NULL, pdsch, NULL, is_sib1, 0, SI_RNTI, fapi_beam, 1, pdu_index);
  LOG_D(NR_MAC,
        "OtherSI:bwpStart %d, bwpSize %d, rbStart %d, rbSize %d, dlDmrsSymbPos = 0x%x\n",
        pdsch_pdu_rel15->BWPStart,
        pdsch_pdu_rel15->BWPSize,
        pdsch_pdu_rel15->rbStart,
        pdsch_pdu_rel15->rbSize,
        pdsch_pdu_rel15->dlDmrsSymbPos);

  /* Fill PDCCH DL DCI PDU */
  nfapi_nr_dl_dci_pdu_t *dci_pdu = prepare_dci_pdu(pdcch_pdu_rel15,
                                                   scc,
                                                   search_space,
                                                   coreset,
                                                   pdsch->ant_port_idx.spatialStreamIndices,
                                                   aggregation_level,
                                                   cce_index,
                                                   fapi_beam,
                                                   SI_RNTI);
  pdcch_pdu_rel15->numDlDci++;

  /* DCI payload */
  int dci_format = NR_DL_DCI_FORMAT_1_0;
  int rnti_type = TYPE_SI_RNTI_;
  dci_pdu_rel15_t dci_payload = prepare_dci_dl_payload(cell,
                                                       NULL,
                                                       rnti_type,
                                                       NR_SearchSpace__searchSpaceType_PR_common,
                                                       pdsch_pdu_rel15,
                                                       pdsch,
                                                       NULL,
                                                       1,
                                                       0,
                                                       0,
                                                       is_sib1);

  fill_dci_pdu_rel15(NULL,
                     NULL,
                     NULL,
                     dci_pdu,
                     &dci_payload,
                     dci_format,
                     rnti_type,
                     0,
                     search_space,
                     coreset,
                     0,
                     cell->cset0_bwp_size);

  LOG_D(MAC,
        "BWPSize: %3i, BWPStart: %3i, SubcarrierSpacing: %i, CyclicPrefix: %i, StartSymbolIndex: %i, DurationSymbols: %i, "
        "CceRegMappingType: %i, RegBundleSize: %i, InterleaverSize: %i, CoreSetType: %i, ShiftIndex: %i, precoderGranularity: %i, "
        "numDlDci: %i\n",
        pdcch_pdu_rel15->BWPSize,
        pdcch_pdu_rel15->BWPStart,
        pdcch_pdu_rel15->SubcarrierSpacing,
        pdcch_pdu_rel15->CyclicPrefix,
        pdcch_pdu_rel15->StartSymbolIndex,
        pdcch_pdu_rel15->DurationSymbols,
        pdcch_pdu_rel15->CceRegMappingType,
        pdcch_pdu_rel15->RegBundleSize,
        pdcch_pdu_rel15->InterleaverSize,
        pdcch_pdu_rel15->CoreSetType,
        pdcch_pdu_rel15->ShiftIndex,
        pdcch_pdu_rel15->precoderGranularity,
        pdcch_pdu_rel15->numDlDci);
}

static bool check_sib1_tda(nr_cell_sched_t *cell,
                           NR_sched_pdcch_t *sched_pdcch,
                           NR_beam_alloc_t *beam,
                           int aggregation_level,
                           int cce_index,
                           int tda,
                           int ssb_index)
{
  NR_COMMON_channels_t *cc = &cell->common_channels;
  NR_ServingCellConfigCommon_t *scc = cc->ServingCellConfigCommon;
  NR_Type0_PDCCH_CSS_config_t *type0_PDCCH_CSS_config = &cell->type0_PDCCH_CSS_config[ssb_index];
  default_table_type_t table_type = get_default_table_type(type0_PDCCH_CSS_config->type0_pdcch_ss_mux_pattern);
  // If the PDSCH was scheduled with SI-RNTI in PDCCH Type0 common search space,
  // the UE may assume that this PDSCH resource allocation is not applied (Table 5.1.2.1.1-4 and 5 in 38.214)
  int row = tda + 1;
  if (table_type == defaultB && (row == 12 || row == 13 || row == 14))
    return false;
  if (table_type == defaultC && (row == 1 || row == 6 || row == 7 ||row > 12))
    return false;
  // assuming normal CP
  NR_tda_info_t tda_info = get_info_from_tda_tables(table_type, tda, scc->dmrs_TypeA_Position, true);
  // SIB1 TDA going to the last symbol would cause overlap with CSI-RS
  if (!tda_info.valid_tda || tda_info.startSymbolIndex + tda_info.nrOfSymbols == 14)
    return false;
  if (tda_info.startSymbolIndex < type0_PDCCH_CSS_config->first_symbol_index + type0_PDCCH_CSS_config->num_symbols)
    return false;

  cell->sib1_pdsch[ssb_index] = allocate_sib1(cell,
                                              sched_pdcch,
                                              type0_PDCCH_CSS_config,
                                              aggregation_level,
                                              cce_index,
                                              tda,
                                              &tda_info,
                                              beam->idx,
                                              cc->sib1_bcch_length);

  if (cell->sib1_pdsch[ssb_index].tb_size > 0) {
    LOG_D(NR_MAC, "Found TDA for SIB1: %d\n", tda);
    return true;
  } else {
    return false;
  }
}

void schedule_nr_sib1(nr_cell_sched_t *cell,
                      frame_t frameP,
                      slot_t slotP,
                      nfapi_nr_dl_tti_request_t *DL_req,
                      nfapi_nr_tx_data_request_t *TX_req)
{
  /* already mutex protected: held in gNB_dlsch_ulsch_scheduler() */
  NR_COMMON_channels_t *cc = &cell->common_channels;
  NR_ServingCellConfigCommon_t *scc = cc->ServingCellConfigCommon;
  const int L_max = get_max_ssbs(scc);

  for (int i = 0; i < L_max; i++) {

    NR_Type0_PDCCH_CSS_config_t *type0_PDCCH_CSS_config = &cell->type0_PDCCH_CSS_config[i];

    if (is_type0_occasion(scc, type0_PDCCH_CSS_config, frameP, slotP) && type0_PDCCH_CSS_config->num_rbs > 0) {
      AssertFatal(is_dl_slot(slotP, &cell->frame_structure),
                  "Trying to schedule SIB1 for SSB %d in slot %d which is not DL. Check searchSpaceZero configuration.\n",
                  type0_PDCCH_CSS_config->ssb_index,
                  slotP);
      const int n_slots_frame = cell->frame_structure.numb_slots_frame;
      int beam_index = get_beam_from_ssbidx(cell, i);
      NR_beam_alloc_t beam = beam_allocation_procedure(&cell->beam_info, frameP, slotP, beam_index, n_slots_frame);
      AssertFatal(beam.idx >= 0, "Cannot allocate SIB1 corresponding to SSB %d in any available beam\n", i);
      LOG_D(NR_MAC,"(%d.%d) SIB1 transmission: ssb_index %d\n", frameP, slotP, type0_PDCCH_CSS_config->ssb_index);
      NR_sched_pdcch_t sched_pdcch = set_pdcch_structure(cell,
                                                         &cell->sched_ctrlSIB1->search_space[i],
                                                         &cell->sched_ctrlSIB1->coreset,
                                                         scc,
                                                         NULL,
                                                         type0_PDCCH_CSS_config);

      int nr_of_candidates, aggregation_level;
      for (int c = 0; c < 3; c++) {
        find_aggregation_candidates(&aggregation_level,
                                    &nr_of_candidates,
                                    &cell->sched_ctrlSIB1->search_space[i],
                                    4 << c);
        if (nr_of_candidates > 0)
          break; // choosing the lower value of aggregation level available
      }
      AssertFatal(nr_of_candidates > 0, "nr_of_candidates is 0\n");
      int cce_index = find_pdcch_candidate(cell,
                                           aggregation_level,
                                           nr_of_candidates,
                                           beam.idx,
                                           &sched_pdcch,
                                           &cell->sched_ctrlSIB1->coreset,
                                           0);

      bool res = false;
      if (cell->sib1_pdsch[i].time_domain_allocation < 0) {
        for (int t = 0; t < 16; t++) {
          if (check_sib1_tda(cell, &sched_pdcch, &beam, aggregation_level, cce_index, t, i)) {
            res = true;
            break;
          }
        }
      }
      AssertFatal(cell->sib1_pdsch[i].time_domain_allocation >= 0, "Couldn't select any TDA for SIB1\n");
      if (!res)
        res = check_sib1_tda(cell,
                             &sched_pdcch,
                             &beam,
                             aggregation_level,
                             cce_index,
                             cell->sib1_pdsch[i].time_domain_allocation,
                             i);
      int tb_size = cell->sib1_pdsch[i].tb_size;
      AssertFatal(res && tb_size > 0, "Couldn't allocate TB for SIB1 for an already allocated TDA\n");
      nfapi_nr_dl_tti_request_body_t *dl_req = &DL_req->dl_tti_request_body;
      int pdu_index = cell->pdu_index++;
      nr_fill_nfapi_dl_SIB_pdu(cell,
                               &cell->sib1_pdsch[i],
                               &sched_pdcch,
                               &cell->sched_ctrlSIB1->search_space[i],
                               &cell->sched_ctrlSIB1->coreset,
                               aggregation_level,
                               cce_index,
                               dl_req,
                               pdu_index,
                               true,
                               beam_index);

      const int ntx_req = TX_req->Number_of_PDUs;
      nfapi_nr_pdu_t *tx_req = &TX_req->pdu_list[ntx_req];

      // Data to be transmitted
      memcpy(tx_req->TLVs[0].value.direct, cc->sib1_bcch_pdu, tb_size);

      tx_req->PDU_index  = pdu_index;
      tx_req->num_TLV = 1;
      tx_req->TLVs[0].tag = 0;
      tx_req->TLVs[0].length = tb_size;
      tx_req->PDU_length = compute_PDU_length(tx_req->num_TLV, tx_req->TLVs[0].length);
      TX_req->Number_of_PDUs++;
      TX_req->SFN = frameP;
      TX_req->Slot = slotP;

      type0_PDCCH_CSS_config->active = false;

      T(T_GNB_MAC_DL_PDU_WITH_DATA,
        T_INT(0),
        T_INT(0),
        T_INT(0xffff),
        T_INT(frameP),
        T_INT(slotP),
        T_INT(0 /* harq_pid */),
        T_BUFFER(cc->sib1_bcch_pdu, cc->sib1_bcch_length));
    }
  }
}

static int other_si_dl_symbols(const frame_structure_t *fs, int slot)
{
  if (fs->frame_type == FDD)
    return NR_SYMBOLS_PER_SLOT;
  const tdd_bitmap_t *bm = &fs->period_cfg.tdd_slot_bitmap[get_slot_idx_in_period(slot, fs)];
  if (bm->slot_type == TDD_NR_DOWNLINK_SLOT)
    return NR_SYMBOLS_PER_SLOT;
  // The RU limits a mixed-slot burst to the symbols configured as DL.
  return bm->slot_type == TDD_NR_MIXED_SLOT ? bm->num_dl_symbols : 0;
}

static bool configure_other_si_tda(const NR_ServingCellConfigCommon_t *scc,
                                   NR_PDSCH_TimeDomainResourceAllocationList_t *list,
                                   int index,
                                   NR_sched_other_si_t *si)
{
  const int row = NR_OTHER_SI_TDA_FIRST + index;
  if (row >= list->list.count)
    return false;

  const NR_tda_info_t tda = set_tda_info_from_list(list, row);
  DevAssert(tda.mapping_type == typeA);
  const int start = tda.startSymbolIndex;
  const int length = tda.nrOfSymbols;
  const int end = start + length;
  const int pdcch_end = si->pdcch.StartSymbolIndex + si->pdcch.DurationSymbols;
  // TS 38.214 table 5.1.2.1-1 and TS 38.211 clause 7.4.1.1.2 constrain the DMRS time allocation.
  const int l0 = scc->dmrs_TypeA_Position == NR_ServingCellConfigCommon__dmrs_TypeA_Position_pos2 ? 2 : 3;
  if (start < pdcch_end || length < 3 || start > l0 || end <= l0 || end > NR_SYMBOLS_PER_SLOT || (l0 == 3 && end == 4))
    return false;

  const NR_pdsch_dmrs_t dmrs = get_dl_dmrs_params(scc, NULL, &tda, 1);
  if (!dmrs.dl_dmrs_symb_pos || (dmrs.dl_dmrs_symb_pos & ~SL_to_bitmap(start, length))
      || dmrs.N_PRB_DMRS * dmrs.N_DMRS_SLOT >= 12 * length)
    return false;

  si->tda[index] = tda;
  si->dmrs[index] = dmrs;
  return true;
}

static bool allocate_other_si_pdsch(const NR_sched_other_si_t *si,
                                    uint8_t tda_mask,
                                    uint32_t length,
                                    uint16_t *vrb_map,
                                    NR_sched_pdsch_t *pdsch)
{
  for (int i = 0; i < NR_OTHER_SI_NUM_TDAS; ++i) {
    if (!(tda_mask & (1u << i)))
      continue;
    *pdsch = (NR_sched_pdsch_t){
        .bwp_info = si->bwp,
        .time_domain_allocation = NR_OTHER_SI_TDA_FIRST + i,
        .tda_info = si->tda[i],
        .dmrs_parms = si->dmrs[i],
        .nrOfLayers = 1,
    };
    if (update_rb_mcs_tbs(pdsch, length, vrb_map))
      return true;
  }
  return false;
}

bool nr_mac_configure_other_si_scheduling(nr_cell_sched_t *cell)
{
  NR_COMMON_channels_t *cc = &cell->common_channels;
  NR_sched_other_si_t *si = &cell->other_si;
  *si = (NR_sched_other_si_t){.window_start = -1};
  NR_ServingCellConfigCommon_t *scc = cc->ServingCellConfigCommon;
  NR_BWP_DownlinkCommon_t *bwp = scc->downlinkConfigCommon->initialDownlinkBWP;
  const NR_PDCCH_ConfigCommon_t *pdcch = bwp->pdcch_ConfigCommon->choice.setup;
  DevAssert(pdcch->searchSpaceOtherSystemInformation);
  for (int i = 0; i < pdcch->commonSearchSpaceList->list.count; ++i) {
    NR_SearchSpace_t *ss = pdcch->commonSearchSpaceList->list.array[i];
    if (ss->searchSpaceId == *pdcch->searchSpaceOtherSystemInformation)
      si->ss = ss;
  }
  DevAssert(si->ss && si->ss->controlResourceSetId);
  si->coreset = get_coreset(cell, scc, NULL, *si->ss->controlResourceSetId);
  si->bwp = get_pdsch_bwp_start_size(cell, NULL);
  si->pdcch = set_pdcch_structure(cell, si->ss, si->coreset, scc, &bwp->genericParameters, NULL);
  si->pdcch_vrb_start = si->pdcch.BWPStart;
  if (si->coreset->controlResourceSetId != 0) {
    si->pdcch_vrb_start = (si->pdcch.BWPStart + 5) / 6 * 6 + si->pdcch.rb_start;
    // DCI 1_0 in a common search space places PDSCH VRB 0 at the first RB of this CORESET.
    si->bwp.bwpStart = si->pdcch_vrb_start;
  }
  const NR_SCS_SpecificCarrier_t *carrier = scc->downlinkConfigCommon->frequencyInfoDL->scs_SpecificCarrierList.list.array[0];
  const int carrier_end = min(MAX_BWP_SIZE, carrier->offsetToCarrier + carrier->carrierBandwidth);
  const int n_cce = si->pdcch.n_rb * si->pdcch.DurationSymbols / NR_NB_REG_PER_CCE;
  for (int aggregation = 16; aggregation > 0 && !si->num_candidates; aggregation >>= 1) {
    if (aggregation <= n_cce)
      find_aggregation_candidates(&si->aggregation, &si->num_candidates, si->ss, aggregation);
  }
  const int pdsch_rbs = min(si->bwp.bwpSize, carrier_end - si->bwp.bwpStart);
  if (!si->num_candidates || si->pdcch_vrb_start < carrier->offsetToCarrier || si->pdcch_vrb_start + si->pdcch.n_rb > carrier_end
      || pdsch_rbs <= 0) {
    LOG_E(NR_MAC, "Other SI requires a usable CORESET and downlink BWP\n");
    return false;
  }
  si->bwp.bwpSize = pdsch_rbs;

  NR_PDSCH_TimeDomainResourceAllocationList_t *list = bwp->pdsch_ConfigCommon->choice.setup->pdsch_TimeDomainAllocationList;
  uint8_t valid_tdas = 0;
  for (int i = 0; i < NR_OTHER_SI_NUM_TDAS; ++i) {
    if (configure_other_si_tda(scc, list, i, si))
      valid_tdas |= 1u << i;
  }

  const frame_structure_t *fs = &cell->frame_structure;
  int period, offset;
  get_monitoring_period_offset(si->ss, &period, &offset);
  const int si_period = NR_OTHER_SI_PERIOD_FRAMES * fs->numb_slots_frame;
  if (si_period % period != 0) {
    LOG_E(NR_MAC,
          "Other SI search space period %d and offset %d cannot provide coverage in every %d-slot SI period\n",
          period,
          offset,
          si_period);
    return false;
  }
  const int duration = si->ss->duration ? *si->ss->duration : 1;
  const uint16_t symbols = nr_pdcch_monitoring_symbols_mask(si->ss->monitoringSymbolsWithinSlot, NR_SYMBOLS_PER_SLOT);
  DevAssert(count_bits64(symbols) == 1);
  const int num_ssb = cc->num_active_ssb;
  DevAssert(num_ssb > 0 && num_ssb <= MAX_NUM_OF_SSB);
  uint16_t empty_vrb_map[MAX_BWP_SIZE] = {0};
  const int num_payloads = 1 + (cc->other_sib_bcch_length[1] > 0);
  for (int payload = 0; payload < num_payloads; ++payload) {
    const int length = cc->other_sib_bcch_length[payload];
    if (length <= 0 || (size_t)length > sizeof(cc->other_sib_bcch_pdu[payload])) {
      LOG_E(NR_MAC, "Invalid Other SI payload %d length %d\n", payload, length);
      return false;
    }
    uint8_t fits_payload = 0;
    for (int i = 0; i < NR_OTHER_SI_NUM_TDAS; ++i) {
      NR_sched_pdsch_t pdsch;
      if (allocate_other_si_pdsch(si, valid_tdas & (1u << i), length, empty_vrb_map, &pdsch))
        fits_payload |= 1u << i;
    }

    uint64_t covered_ssbs = 0;
    int occasion = 0;
    for (int slot = 0; slot < NR_OTHER_SI_WINDOW_SLOTS; ++slot) {
      const int abs_slot = payload * NR_OTHER_SI_WINDOW_SLOTS + slot;
      if (!nr_si_pdcch_monitoring_occasions(fs, abs_slot, period, offset, duration, symbols, si->coreset->duration))
        continue;
      // TS 38.331 clause 5.2.2.3.2 maps PDCCH occasions to SSBs even when PDSCH cannot be sent.
      const int ssb_index = cc->ssb_index[occasion++ % num_ssb];
      const int dl_symbols = other_si_dl_symbols(fs, abs_slot);
      NR_other_si_occasion_t *entry = &si->occasions[payload][slot];
      entry->ssb_index = ssb_index;
      for (int i = 0; i < NR_OTHER_SI_NUM_TDAS; ++i) {
        if ((valid_tdas & (1u << i)) && si->tda[i].startSymbolIndex + si->tda[i].nrOfSymbols <= dl_symbols)
          entry->tda_mask |= 1u << i;
      }
      if (entry->tda_mask & fits_payload)
        covered_ssbs |= UINT64_C(1) << ssb_index;
    }
    if (count_bits64(covered_ssbs) != num_ssb) {
      LOG_E(NR_MAC,
            "Other SI search space period %d and offset %d fit %d of %d SSBs in SI window %d (%d bytes)\n",
            period,
            offset,
            count_bits64(covered_ssbs),
            num_ssb,
            payload + 1,
            length);
      return false;
    }
  }
  return true;
}

void schedule_nr_other_sib(nr_cell_sched_t *cell,
                           frame_t frame,
                           slot_t slot,
                           nfapi_nr_dl_tti_request_t *DL_req,
                           nfapi_nr_tx_data_request_t *TX_req)
{
  NR_sched_other_si_t *si = &cell->other_si;
  if (!si->ss)
    return;

  const int slots_per_frame = cell->frame_structure.numb_slots_frame;
  const int period_slot = (frame % NR_OTHER_SI_PERIOD_FRAMES) * slots_per_frame + slot;
  const int payload_idx = period_slot / NR_OTHER_SI_WINDOW_SLOTS;
  if (payload_idx >= (int)sizeofArray(si->occasions))
    return;
  const int window_slot = period_slot % NR_OTHER_SI_WINDOW_SLOTS;
  const NR_other_si_occasion_t *occasion = &si->occasions[payload_idx][window_slot];
  if (!occasion->tda_mask)
    return;

  const int window_start = frame * slots_per_frame + slot - window_slot;
  if (si->window_start != window_start) {
    si->window_start = window_start;
    si->sent_ssbs = 0;
  }
  const int ssb_index = occasion->ssb_index;
  const uint64_t ssb_bit = UINT64_C(1) << ssb_index;
  if ((si->sent_ssbs & ssb_bit) || cell->type0_PDCCH_CSS_config[ssb_index].num_rbs == 0)
    return;

  NR_COMMON_channels_t *cc = &cell->common_channels;
  const int num_total_bytes = cc->other_sib_bcch_length[payload_idx];
  nfapi_nr_dl_tti_request_body_t *dl_req = &DL_req->dl_tti_request_body;
  if (num_total_bytes <= 0 || (size_t)num_total_bytes > sizeof(cc->other_sib_bcch_pdu[payload_idx])
      || dl_req->nPDUs + 2 > NFAPI_NR_MAX_DL_TTI_PDUS || TX_req->Number_of_PDUs >= NFAPI_NR_MAX_TX_REQUEST_PDUS)
    return;

  const int beam_index = get_beam_from_ssbidx(cell, ssb_index);
  const NR_beam_alloc_t beam = beam_allocation_procedure(&cell->beam_info, frame, slot, beam_index, slots_per_frame);
  if (beam.idx < 0)
    return;

  NR_sched_pdcch_t pdcch = si->pdcch;
  pdcch.BWPStart = si->pdcch_vrb_start;
  const int cce_index = find_pdcch_candidate(cell, si->aggregation, si->num_candidates, beam.idx, &pdcch, si->coreset, 0);
  uint16_t *vrb_map = cc->vrb_map[beam.idx];
  const int ntx_req = TX_req->Number_of_PDUs;
  nfapi_nr_pdu_t *tx_req = &TX_req->pdu_list[ntx_req];
  NR_sched_pdsch_t sched_pdsch_otherSI;
  if (cce_index < 0 || !allocate_other_si_pdsch(si, occasion->tda_mask, num_total_bytes, vrb_map, &sched_pdsch_otherSI)
      || sched_pdsch_otherSI.tb_size > sizeof(tx_req->TLVs[0].value.direct)) {
    reset_beam_status(&cell->beam_info, frame, slot, beam_index, slots_per_frame, beam.new_beam);
    return;
  }

  // PDCCH and PDSCH use disjoint symbols, so both allocations can be checked before either is committed.
  fill_pdcch_vrb_map(cell, &pdcch, cce_index, si->aggregation, beam.idx);
  const NR_tda_info_t *tda_info = &sched_pdsch_otherSI.tda_info;
  const uint16_t pdsch_symbols = SL_to_bitmap(tda_info->startSymbolIndex, tda_info->nrOfSymbols);
  for (int rb = 0; rb < sched_pdsch_otherSI.rbSize; rb++) {
    vrb_map[sched_pdsch_otherSI.bwp_info.bwpStart + sched_pdsch_otherSI.rbStart + rb] |= pdsch_symbols;
  }
  sched_pdsch_otherSI.ant_port_idx.numSpatialStreamIndices = 1;
  sched_pdsch_otherSI.ant_port_idx.spatialStreamIndices[0] = cell->radio_config.spatial_stream_index[beam.idx];

  // The RB search may end at the carrier edge. DCI 1_0 still uses the full CORESET0 width.
  sched_pdsch_otherSI.bwp_info.bwpSize = cell->cset0_bwp_size;
  int pdu_index = cell->pdu_index++;
  nr_fill_nfapi_dl_SIB_pdu(cell,
                           &sched_pdsch_otherSI,
                           &si->pdcch,
                           si->ss,
                           si->coreset,
                           si->aggregation,
                           cce_index,
                           dl_req,
                           pdu_index,
                           false,
                           beam_index);

  const uint8_t *sib_bcch_pdu = cc->other_sib_bcch_pdu[payload_idx];
  uint8_t *tb = (uint8_t *)tx_req->TLVs[0].value.direct;
  memcpy(tb, sib_bcch_pdu, num_total_bytes);
  memset(tb + num_total_bytes, 0, sched_pdsch_otherSI.tb_size - num_total_bytes);
  tx_req->PDU_index = pdu_index;
  tx_req->num_TLV = 1;
  tx_req->TLVs[0].tag = 0;
  tx_req->TLVs[0].length = sched_pdsch_otherSI.tb_size;
  tx_req->PDU_length = compute_PDU_length(tx_req->num_TLV, tx_req->TLVs[0].length);
  TX_req->Number_of_PDUs++;
  TX_req->SFN = frame;
  TX_req->Slot = slot;
  si->sent_ssbs |= ssb_bit;

  LOG_D(NR_MAC, "(%d.%d) otherSIB payload %d transmission for SSB index %d\n", frame, slot, payload_idx, ssb_index);
  T(T_GNB_MAC_DL_PDU_WITH_DATA,
    T_INT(0),
    T_INT(0),
    T_INT(SI_RNTI),
    T_INT(frame),
    T_INT(slot),
    T_INT(0), // harq_pid
    T_BUFFER(sib_bcch_pdu, num_total_bytes));
}
