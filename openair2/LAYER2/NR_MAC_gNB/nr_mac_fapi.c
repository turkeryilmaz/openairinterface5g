/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "nr_mac_fapi.h"
#include <softmodem-common.h>
#include "mac_proto.h"
#include "nfapi/oai_integration/vendor_ext.h"
#include "openair2/LAYER2/nr_rlc/nr_rlc_oai_api.h"

int nr_mac_handle_slot_indication(const nfapi_nr_slot_indication_scf_t *ind, NR_Sched_Rsp_t *rsp)
{
  module_id_t mod_id = 0;
  int phy_id = ind->header.phy_id;
  reset_sched_response(rsp, ind->sfn, ind->slot, mod_id, phy_id);
  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  nr_cell_sched_t* cell = nr_mac_get_cell_by_phy_id(nrmac, ind->header.phy_id);
  start_meas(&cell->gNB_scheduler);
  gNB_dlsch_ulsch_scheduler(nrmac, cell, ind->sfn, ind->slot, rsp);
  stop_meas(&cell->gNB_scheduler);
  NR_SCHED_UNLOCK(&nrmac->sched_lock);
  return 0;
}

int nr_mac_handle_rach_indication(const nfapi_nr_rach_indication_t *rach_ind)
{
  if (rach_ind->number_of_pdus == 0)
    return 0;

  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  nr_cell_sched_t* cell = nr_mac_get_cell_by_phy_id(nrmac, rach_ind->header.phy_id);
  for (const nfapi_nr_prach_indication_pdu_t *rach = rach_ind->pdu_list; rach < rach_ind->pdu_list + rach_ind->number_of_pdus; ++rach) {
    if (rach->num_preamble > 1) {
      LOG_E(MAC, "Not more than 1 preamble per RACH PDU supported, ignoring the rest\n");
    }
    nr_initiate_ra_proc(nrmac,
                        cell,
                        rach_ind->sfn,
                        rach_ind->slot,
                        rach->preamble_list[0].preamble_index,
                        rach->freq_index,
                        rach->symbol_index,
                        rach->preamble_list[0].timing_advance,
                        rach->preamble_list[0].preamble_pwr);
  }
  NR_SCHED_UNLOCK(&nrmac->sched_lock);
  return 0;
}

static uint32_t pucch_uci_handle(const nfapi_nr_uci_t *pdu)
{
  switch (pdu->pdu_type) {
    case NFAPI_NR_UCI_FORMAT_0_1_PDU_TYPE:
      return pdu->pucch_pdu_format_0_1.handle;
    case NFAPI_NR_UCI_FORMAT_2_3_4_PDU_TYPE:
      return pdu->pucch_pdu_format_2_3_4.handle;
    default:
      return 0;
  }
}

static bool valid_msg4_pucch_member(const nfapi_nr_uci_t *pdu, const NR_UE_info_t *UE, bool sr)
{
  if (pdu->pdu_type != NFAPI_NR_UCI_FORMAT_0_1_PDU_TYPE)
    return false;
  const nfapi_nr_uci_pucch_pdu_format_0_1_t *uci = &pdu->pucch_pdu_format_0_1;
  return uci->rnti == UE->rnti && uci->pucch_format == 0 && uci->pduBitmap == (2 | sr) && uci->harq.num_harq == 1
         && uci->harq.harq_confidence_level <= 1 && uci->harq.harq_list[0].harq_value <= 1
         && (!sr || (uci->sr.sr_indication <= 1 && uci->sr.sr_confidence_level <= 1));
}

int nr_mac_handle_uci_indication(const nfapi_nr_uci_indication_t *uci_ind)
{
  if (uci_ind->num_ucis == 0)
    return 0;

  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  nr_cell_sched_t *cell = nr_mac_get_cell_by_phy_id(nrmac, uci_ind->header.phy_id);
  const frame_t frame = uci_ind->sfn;
  const slot_t slot = uci_ind->slot;
  const int count = uci_ind->uci_list ? min(uci_ind->num_ucis, NFAPI_NR_UCI_IND_MAX_PDU) : 0;
  uint16_t paired_rnti[NR_NB_RA_PROC_MAX];
  int paired_count = 0;
  if (NFAPI_MODE == NFAPI_MONOLITHIC) {
    // A result can remove its current UE and compact the list; higher indices have already been handled.
    for (size_t n = seq_arr_size(&nrmac->UE_info.access_ue_list); n-- > 0;) {
      NR_UE_info_t *UE = *(NR_UE_info_t **)seq_arr_at(&nrmac->UE_info.access_ue_list, n);
      if (!UE || UE->pcell != cell || !UE->ra)
        continue;
      NR_RA_t *ra = UE->ra;
      const NR_msg4_feedback_t expected = ra->msg4_feedback;
      if (!expected.cookie || expected.frame != frame || expected.slot != slot)
        continue;
      DevAssert(paired_count < sizeofArray(paired_rnti));
      paired_rnti[paired_count++] = UE->rnti;
      // Clear before a successful ACK can move the UE and free its RA context.
      memset(&ra->msg4_feedback, 0, sizeof(ra->msg4_feedback));
      NR_UE_sched_ctrl_t *sc = &UE->UE_sched_ctrl;
      if (ra->ra_state != nrRA_WAIT_Msg4_MsgB_ACK || ra->ra_type != RA_4_STEP || ra->harq_pid != expected.harq_pid
          || expected.harq_pid >= NR_MAX_HARQ_PROCESSES || sc->feedback_dl_harq.head != expected.harq_pid)
        continue;
      const NR_UE_harq_t *harq = &sc->harq_processes[expected.harq_pid];
      if (!harq->is_waiting || harq->feedback_frame != frame || harq->feedback_slot != slot || harq->round != expected.round)
        continue;
      const nfapi_nr_uci_pucch_pdu_format_0_1_t *members[2] = {NULL, NULL};
      int seen[2] = {0, 0};
      for (int i = 0; i < count; i++) {
        const nfapi_nr_uci_t *pdu = &uci_ind->uci_list[i];
        const uint32_t handle = pucch_uci_handle(pdu);
        if ((handle & ~1u) != expected.cookie)
          continue;
        const int role = handle & 1;
        seen[role]++;
        if (valid_msg4_pucch_member(pdu, UE, expected.sr[role]))
          members[role] = &pdu->pucch_pdu_format_0_1;
      }
      nfapi_nr_uci_pucch_pdu_format_0_1_t result = {
          .rnti = UE->rnti,
          .pduBitmap = 2,
          .pucch_format = 0,
          .ul_cqi = 0xff,
          .timing_advance = 0xffff,
          .harq = {.num_harq = 1, .harq_confidence_level = 1, .harq_list = {{.harq_value = 1}}}};
      if (seen[0] == 1 && seen[1] == 1 && members[0] && members[1]) {
        const bool good0 = members[0]->harq.harq_confidence_level == 0;
        const bool good1 = members[1]->harq.harq_confidence_level == 0;
        if (good0 != good1)
          result = *members[good1];
      }
      handle_nr_uci_pucch_0_1(nrmac, cell, frame, slot, &result);
    }
  }
  for (int i = 0; i < count; i++) {
    const nfapi_nr_uci_t *pdu = &uci_ind->uci_list[i];
    const uint16_t rnti = pdu->pdu_type == NFAPI_NR_UCI_FORMAT_0_1_PDU_TYPE     ? pdu->pucch_pdu_format_0_1.rnti
                          : pdu->pdu_type == NFAPI_NR_UCI_FORMAT_2_3_4_PDU_TYPE ? pdu->pucch_pdu_format_2_3_4.rnti
                                                                                : 0;
    bool paired = false;
    for (int n = 0; n < paired_count; n++)
      paired |= paired_rnti[n] == rnti;
    if (NFAPI_MODE == NFAPI_MONOLITHIC && (pucch_uci_handle(pdu) || paired))
      continue; // An invalid or stale pair must not acknowledge a different HARQ process.
    switch (pdu->pdu_type) {
      case NFAPI_NR_UCI_PUSCH_PDU_TYPE:
        LOG_E(MAC, "%s(): unhandled NFAPI_NR_UCI_PUSCH_PDU_TYPE\n", __func__);
        break;

      case NFAPI_NR_UCI_FORMAT_0_1_PDU_TYPE: {
        const nfapi_nr_uci_pucch_pdu_format_0_1_t *uci_pdu = &pdu->pucch_pdu_format_0_1;
        handle_nr_uci_pucch_0_1(nrmac, cell, uci_ind->sfn, uci_ind->slot, uci_pdu);
        break;
      }

      case NFAPI_NR_UCI_FORMAT_2_3_4_PDU_TYPE: {
        const nfapi_nr_uci_pucch_pdu_format_2_3_4_t *uci_pdu = &pdu->pucch_pdu_format_2_3_4;
        handle_nr_uci_pucch_2_3_4(nrmac, cell, uci_ind->sfn, uci_ind->slot, uci_pdu);
        break;
      }
    }
  }
  NR_SCHED_UNLOCK(&nrmac->sched_lock);
  return 0;
}

int nr_mac_handle_crc_indication(const nfapi_nr_crc_indication_t *crc_ind)
{
  if (crc_ind->number_crcs == 0)
    return 0;

  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  nr_cell_sched_t *cell = nr_mac_get_cell_by_phy_id(nrmac, crc_ind->header.phy_id);
  for (const nfapi_nr_crc_t *crc = crc_ind->crc_list; crc < crc_ind->crc_list + crc_ind->number_crcs; ++crc) {
    nr_rx_sdu_crc(nrmac, cell, crc_ind->sfn, crc_ind->slot, crc);
  }
  NR_SCHED_UNLOCK(&nrmac->sched_lock);
  return 0;
}

int nr_mac_handle_rx_data_indication(const nfapi_nr_rx_data_indication_t *rx_ind)
{
  if (rx_ind->number_of_pdus == 0)
    return 0;

  /* RLC PDUs of all UEs, delivered once sched_lock is released; entries point
   * into the PDUs of rx_ind. */
  struct rlc_ind {
    nr_rlc_data_ind_t data[MAX_NUM_DATA_IND];
    int num_data;
    rnti_t rnti;
  } rlc_ind[64];
  DevAssert(rx_ind->number_of_pdus < 64);
  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  nr_cell_sched_t *cell = nr_mac_get_cell_by_phy_id(nrmac, rx_ind->header.phy_id);
  start_meas(&cell->rx_ulsch_sdu);
  for (int i = 0; i < rx_ind->number_of_pdus; ++i) {
    const nfapi_nr_rx_data_pdu_t *rx = &rx_ind->pdu_list[i];
    struct rlc_ind *rlci = &rlc_ind[i];
    rlci->num_data = 0; // initialize to "no data"
    rlci->rnti = nr_rx_sdu_rx(nrmac, cell, rx_ind->sfn, rx_ind->slot, rx, rlci->data, &rlci->num_data);
  }
  stop_meas(&cell->rx_ulsch_sdu);
  NR_SCHED_UNLOCK(&nrmac->sched_lock);

  // RLC has its own lock: deliver outside sched_lock, one call per UE
  for (int i = 0; i < rx_ind->number_of_pdus; ++i) {
    struct rlc_ind *rlci = &rlc_ind[i];
    // nothing to deliver: failed CRC, Msg3 without a UE, or a PDU with only MAC CEs/padding
    if (rlci->num_data > 0)
      nr_mac_rlc_data_ind(nrmac->Mod_id, rlci->rnti, true, rlci->data, rlci->num_data);
  }
  return 0;
}

int nr_mac_handle_srs_indication(const nfapi_nr_srs_indication_t *srs_ind)
{
  if (srs_ind->number_of_pdus == 0)
    return 0;

  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  nr_cell_sched_t *cell = nr_mac_get_cell_by_phy_id(nrmac, srs_ind->header.phy_id);
  for (const nfapi_nr_srs_indication_pdu_t *srs = srs_ind->pdu_list; srs < srs_ind->pdu_list + srs_ind->number_of_pdus; ++srs) {
    handle_nr_srs_measurements(nrmac, cell, srs_ind->sfn, srs_ind->slot, srs);
  }
  NR_SCHED_UNLOCK(&nrmac->sched_lock);
  return 0;
}

int nr_mac_handle_srs_toa_vendor_ext(const nfapi_nr_srs_toa_vendor_ext_indication_t *srs_ind)
{
  if (srs_ind->number_of_pdus == 0)
    return 0;

  gNB_MAC_INST *nrmac = RC.nrmac[0];
  NR_SCHED_LOCK(&nrmac->sched_lock);
  for (const nfapi_nr_srs_toa_vendor_ext_pdu_t *srs = srs_ind->pdu_list; srs < srs_ind->pdu_list + srs_ind->number_of_pdus; ++srs) {
    handle_nr_srs_toa_vendor_ext_measurements(nrmac, srs_ind->sfn, srs_ind->slot, srs->num_ta, srs->ta_offset_nsec, srs->rnti);
  }
  NR_SCHED_UNLOCK(&nrmac->sched_lock);
  return 0;
}
