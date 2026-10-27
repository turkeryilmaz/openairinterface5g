/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _LARGEFILE_SOURCE
#define _FILE_OFFSET_BITS 64
#include "common/utils/LOG/flight_recorder.h"
#include "common/utils/LOG/flight_monitor.h"
#include <errno.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <uhd/exception.hpp>
#include <uhd/version.hpp>
#if UHD_VERSION < 3110000
  #include <uhd/utils/thread_priority.hpp>
#else
  #include <uhd/utils/thread.hpp>
#endif
#include <uhd/convert.hpp>
#include <uhd/usrp/multi_usrp.hpp>
#include <uhd/version.hpp>
#include <boost/lexical_cast.hpp>
#include <boost/algorithm/string.hpp>
#include <boost/thread.hpp>
#include <boost/format.hpp>
#include <iostream>
#include <complex>
#include <fstream>
#include <cmath>
#include <time.h>
#include "common/utils/LOG/log.h"
#include "common_lib.h"
#include "radio_health.h"
#include "radio_gain.h"
#include "assertions.h"
#include "system.h"

#include "common/utils/LOG/vcd_signal_dumper.h"

#include <sys/resource.h>

#include "openair1/PHY/sse_intrin.h"
#include "usrp_converters.hpp"
#include "usrp_tx_burst.h"

/** @addtogroup _USRP_PHY_RF_INTERFACE_
 * @{
 */
extern int usrp_tx_thread;


typedef struct {

  // --------------------------------
  // variables for USRP configuration
  // --------------------------------
  //! USRP device pointer
  uhd::usrp::multi_usrp::sptr usrp;

  //create a send streamer and a receive streamer
  //! USRP TX Stream
  uhd::tx_streamer::sptr tx_stream;
  //! USRP RX Stream
  uhd::rx_streamer::sptr rx_stream;

  //! USRP TX Metadata
  uhd::tx_metadata_t tx_md;
  usrp_tx_burst_state_t tx_burst;
  usrp_tx_error_mailbox_t tx_underflow;
  usrp_tx_error_mailbox_t tx_time_error;
  //! USRP RX Metadata
  uhd::rx_metadata_t rx_md;

  //! Actual common RX/TX sample rate for device timestamp conversions
  double sample_rate;
  int64_t rx_time_origin_secs;
  double rx_time_origin_frac;
  int64_t rx_time_origin_ticks;
  bool rx_time_origin_valid;

  //! TX forward samples. We use usrp_time_offset to get this value
  int tx_forward_nsamps; //166 for 20Mhz

  //! gpio bank to use
  char *gpio_bank;
  //! last beam id actually programmed via trx_set_beam(); UINT16_MAX means none yet
  uint16_t last_beam_id;

  // --------------------------------
  // Debug and output control
  // --------------------------------
  int num_underflows;
  int num_overflows;
  int num_seq_errors;
  int64_t tx_count;
  int64_t rx_count;
  dev_type_t flight_device_type; // immutable before TX/RX owners and async collector start
  int flight_tx_channels;
  uint32_t flight_rx_calls; // owned by the RX reader, independent of variable-size sample reads
  radio_health_device_t *radio_health;
  pthread_t radio_health_async_thread;
  pthread_mutex_t radio_health_async_mutex;
  bool radio_health_async_stop;
  bool radio_health_async_started;
  bool radio_health_rx_previous_time_valid;
  uint64_t radio_health_rx_expected_ticks;
  uint64_t radio_health_queue_high_water;
  double radio_health_rx_sample_rate;
  double radio_health_tx_sample_rate;
  int wait_for_first_pps;
  int use_gps;
  //int first_tx;
  //int first_rx;
  //! timestamp of RX packet
  openair0_timestamp_t rx_timestamp;
} usrp_state_t;

//void print_notes(void)
//{
// Helpful notes
//  std::cout << boost::format("**************************************Helpful Notes on Clock/PPS Selection**************************************\n");
//  std::cout << boost::format("As you can see, the default 10 MHz Reference and 1 PPS signals are now from the GPSDO.\n");
//  std::cout << boost::format("If you would like to use the internal reference(TCXO) in other applications, you must configure that explicitly.\n");
//  std::cout << boost::format("You can no longer select the external SMAs for 10 MHz or 1 PPS signaling.\n");
//  std::cout << boost::format("****************************************************************************************************************\n");
//}

int check_ref_locked(usrp_state_t *s,size_t mboard) {
  std::vector<std::string> sensor_names = s->usrp->get_mboard_sensor_names(mboard);
  bool ref_locked = false;

  if(std::find(sensor_names.begin(), sensor_names.end(), "ref_locked") != sensor_names.end()) {
    std::cout << "Waiting for reference lock..." << std::flush;

    for (int i = 0; i < 30 and not ref_locked; i++) {
      ref_locked = s->usrp->get_mboard_sensor("ref_locked", mboard).to_bool();

      if (not ref_locked) {
        std::cout << "." << std::flush;
        boost::this_thread::sleep(boost::posix_time::seconds(1));
      }
    }

    if(ref_locked) {
      std::cout << "LOCKED" << std::endl;
    } else {
      std::cout << "FAILED" << std::endl;
    }
  } else {
    std::cout << boost::format("ref_locked sensor not present on this board.\n");
  }

  return ref_locked;
}

static int sync_to_gps(openair0_device_t *device)
{
  //uhd::set_thread_priority_safe();
  //std::string args;
  //Set up program options
  //po::options_description desc("Allowed options");
  //desc.add_options()
  //("help", "help message")
  //("args", po::value<std::string>(&args)->default_value(""), "USRP device arguments")
  //;
  //po::variables_map vm;
  //po::store(po::parse_command_line(argc, argv, desc), vm);
  //po::notify(vm);
  //Print the help message
  //if (vm.count("help"))
  //{
  //  std::cout << boost::format("Synchronize USRP to GPS %s") % desc << std::endl;
  // return EXIT_FAILURE;
  //}
  //Create a USRP device
  //std::cout << boost::format("\nCreating the USRP device with: %s...\n") % args;
  //uhd::usrp::multi_usrp::sptr usrp = uhd::usrp::multi_usrp::make(args);
  //std::cout << boost::format("Using Device: %s\n") % usrp->get_pp_string();
  usrp_state_t *s = (usrp_state_t *)device->priv;

  try {
    size_t num_mboards = s->usrp->get_num_mboards();
    size_t num_gps_locked = 0;

    for (size_t mboard = 0; mboard < num_mboards; mboard++) {
      std::cout << "Synchronizing mboard " << mboard << ": " << s->usrp->get_mboard_name(mboard) << std::endl;
      bool ref_locked = check_ref_locked(s,mboard);

      if (ref_locked) {
        std::cout << boost::format("Ref Locked\n");
      } else {
        std::cout << "Failed to lock to GPSDO 10 MHz Reference. Exiting." << std::endl;
        exit(EXIT_FAILURE);
      }

      //Wait for GPS lock
      bool gps_locked = s->usrp->get_mboard_sensor("gps_locked", mboard).to_bool();

      if(gps_locked) {
        num_gps_locked++;
        std::cout << boost::format("GPS Locked\n");
      } else {
        LOG_W(HW,"WARNING:  GPS not locked - time will not be accurate until locked\n");
      }

      //Set to GPS time
      uhd::time_spec_t gps_time = uhd::time_spec_t(time_t(s->usrp->get_mboard_sensor("gps_time", mboard).to_int()));
      s->usrp->set_time_next_pps(gps_time+1.0, mboard);
      //s->usrp->set_time_next_pps(uhd::time_spec_t(0.0));
      
      //Wait for it to apply
      //The wait is 2 seconds because N-Series has a known issue where
      //the time at the last PPS does not properly update at the PPS edge
      //when the time is actually set.
      boost::this_thread::sleep(boost::posix_time::seconds(2));
      //Check times
      gps_time = uhd::time_spec_t(time_t(s->usrp->get_mboard_sensor("gps_time", mboard).to_int()));
      uhd::time_spec_t time_last_pps = s->usrp->get_time_last_pps(mboard);
      std::cout << "USRP time: " << (boost::format("%0.9f") % time_last_pps.get_real_secs()) << std::endl;
      std::cout << "GPSDO time: " << (boost::format("%0.9f") % gps_time.get_real_secs()) << std::endl;
      if (gps_time.get_real_secs() == time_last_pps.get_real_secs())
          std::cout << std::endl << "SUCCESS: USRP time synchronized to GPS time" << std::endl << std::endl;
      else
          std::cerr << std::endl << "ERROR: Failed to synchronize USRP time to GPS time" << std::endl << std::endl;
    }

    if (num_gps_locked == num_mboards and num_mboards > 1) {
      //Check to see if all USRP times are aligned
      //First, wait for PPS.
      uhd::time_spec_t time_last_pps = s->usrp->get_time_last_pps();

      while (time_last_pps == s->usrp->get_time_last_pps()) {
        boost::this_thread::sleep(boost::posix_time::milliseconds(1));
      }

      //Sleep a little to make sure all devices have seen a PPS edge
      boost::this_thread::sleep(boost::posix_time::milliseconds(200));
      //Compare times across all mboards
      bool all_matched = true;
      uhd::time_spec_t mboard0_time = s->usrp->get_time_last_pps(0);

      for (size_t mboard = 1; mboard < num_mboards; mboard++) {
        uhd::time_spec_t mboard_time = s->usrp->get_time_last_pps(mboard);

        if (mboard_time != mboard0_time) {
          all_matched = false;
          std::cerr << (boost::format("ERROR: Times are not aligned: USRP 0=%0.9f, USRP %d=%0.9f")
                        % mboard0_time.get_real_secs()
                        % mboard
                        % mboard_time.get_real_secs()) << std::endl;
        }
      }

      if (all_matched) {
        std::cout << "SUCCESS: USRP times aligned" << std::endl << std::endl;
      } else {
        std::cout << "ERROR: USRP times are not aligned" << std::endl << std::endl;
      }
    }
  } catch (std::exception &e) {
    std::cout << boost::format("\nError: %s") % e.what();
    std::cout << boost::format("This could mean that you have not installed the GPSDO correctly.\n\n");
    std::cout << boost::format("Visit one of these pages if the problem persists:\n");
    std::cout << boost::format(" * N2X0/E1X0: http://files.ettus.com/manual/page_gpsdo.html");
    std::cout << boost::format(" * X3X0: http://files.ettus.com/manual/page_gpsdo_x3x0.html\n\n");
    std::cout << boost::format(" * E3X0: http://files.ettus.com/manual/page_usrp_e3x0.html#e3x0_hw_gps\n\n");
    exit(EXIT_FAILURE);
  }

  return EXIT_SUCCESS;
}

#define ATR_MASK 0x7f //pins controlled by ATR
#define ATR_RX   0x50 //data[4] and data[6]
#define ATR_XX   0x20 //data[5]
#define MAN_MASK ATR_MASK ^ 0xFFF // manually controlled pins

static void trx_usrp_start_interdigital_gpio(openair0_device_t *device, usrp_state_t *s)
{
  AssertFatal(device->type == USRP_X400_DEV,
              "interdigital frontend device for beam management can only be used together with an X400\n");
  // set data direction register (DDR) to output
  s->usrp->set_gpio_attr(s->gpio_bank, "DDR", 0xfff, 0xfff);
  // set lower GPIO#1 to be controlled automatically by ATR (the rest  bits are controlled manually)
  s->usrp->set_gpio_attr(s->gpio_bank, "CTRL", (1 << 1), (1 << 1));
  // set GPIO1 (Tx/Rx1)  to 1 for MHU1 for transmistting
  s->usrp->set_gpio_attr(s->gpio_bank, "ATR_XX", (1 << 1), (1 << 1));
  // set GPIO4 (ID0) to 1 and GPIO2 (TX/RX2) &GPIO3 (ID1) to 0
  s->usrp->set_gpio_attr(s->gpio_bank, "OUT", (1 << 4), 0x1c);
}

static void trx_usrp_start_generic_gpio(usrp_state_t *s)
{
  // setup GPIO for TDD, GPIO(4) = ATR_RX
  // set data direction register (DDR) to output
  s->usrp->set_gpio_attr(s->gpio_bank, "DDR", 0xfff, 0xfff);
  // set bits to be controlled automatically by ATR
  s->usrp->set_gpio_attr(s->gpio_bank, "CTRL", ATR_MASK, 0xfff);
  // set bits to 1 when the radio is only receiving (ATR_RX)
  s->usrp->set_gpio_attr(s->gpio_bank, "ATR_RX", ATR_RX, ATR_MASK);
  // set bits to 1 when the radio is transmitting and receiveing (ATR_XX)
  // (we use full duplex here, because our RX is on all the time - this might need to change later)
  s->usrp->set_gpio_attr(s->gpio_bank, "ATR_XX", ATR_XX, ATR_MASK);
  // set all other pins to manual
  s->usrp->set_gpio_attr(s->gpio_bank, "OUT", MAN_MASK, 0xfff);
}

/*! \brief Called to start the USRP transceiver. Return 0 if OK, < 0 if error
    @param device pointer to the device structure specific to the RF hardware target
*/
static int trx_usrp_start(openair0_device_t *device)
{
  usrp_state_t *s = (usrp_state_t *)device->priv;

  s->gpio_bank = (char *) "FP0"; //good for B210, X310 and N310

#if UHD_VERSION>4000000
  if (device->type == USRP_X400_DEV) {
    // Set every pin on GPIO0 to be controlled by DB0_RF0
    std::vector<std::string> sxx{12, "DB0_RF0"};
    s->gpio_bank = (char *) "GPIO0";
    s->usrp->set_gpio_src(s->gpio_bank, sxx);
  }
#endif

  switch (device->openair0_cfg->gpio_controller) {
    case RU_GPIO_CONTROL_NONE:
      break;
    case RU_GPIO_CONTROL_GENERIC:
      trx_usrp_start_generic_gpio(s);
      break;
    case RU_GPIO_CONTROL_INTERDIGITAL:
      trx_usrp_start_interdigital_gpio(device, s);
      break;
    default:
      AssertFatal(false, "illegal GPIO controller %d\n", device->openair0_cfg->gpio_controller);
  }

  s->wait_for_first_pps = 1;
  s->rx_count = 0;
  s->flight_rx_calls = 0;
  s->tx_count = 0;
  //s->first_tx = 1;
  //s->first_rx = 1;
  s->rx_timestamp = 0;
  s->rx_time_origin_valid = false;

  // wait for next pps
  uhd::time_spec_t last_pps = s->usrp->get_time_last_pps();
  uhd::time_spec_t current_pps = s->usrp->get_time_last_pps();
  while(current_pps == last_pps) {
    boost::this_thread::sleep(boost::posix_time::milliseconds(1));
    current_pps = s->usrp->get_time_last_pps();
  }

  LOG_I(HW,"current pps at %f, starting streaming at %f\n",current_pps.get_real_secs(),current_pps.get_real_secs()+1.0);

  uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_START_CONTINUOUS);
  cmd.time_spec = uhd::time_spec_t(current_pps+1.0);
  cmd.stream_now = false; // start at constant delay
  s->rx_stream->issue_stream_cmd(cmd);

  return 0;
}

static void usrp_flight_record_tx_send(const usrp_state_t *state,
                                       int64_t sequence,
                                       openair0_timestamp_t timestamp,
                                       int samples,
                                       int channels)
{
  if (!flight_recorder_sample(
          FLIGHT_SAMPLE_TX_SEND,
          timestamp,
          timestamp < 0 || samples <= 0 || !state->tx_md.has_time_spec || state->tx_md.start_of_burst || state->tx_md.end_of_burst))
    return;
  const int metadata =
      (state->tx_md.has_time_spec ? 1 : 0) | (state->tx_md.start_of_burst ? 2 : 0) | (state->tx_md.end_of_burst ? 4 : 0);
  flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_SEND, state->flight_device_type, sequence, timestamp, samples, metadata, channels);
}

static void usrp_flight_record_tx_result(const usrp_state_t *state,
                                         int64_t sequence,
                                         openair0_timestamp_t timestamp,
                                         int samples,
                                         int64_t accepted,
                                         int outcome)
{
  if (state->tx_md.has_time_spec && state->tx_md.start_of_burst)
    flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_START_RESULT,
                         state->flight_device_type,
                         sequence,
                         timestamp,
                         samples,
                         accepted,
                         outcome);
  if (!flight_recorder_sample(FLIGHT_SAMPLE_TX_RESULT,
                              timestamp,
                              timestamp < 0 || outcome != 0 || accepted != samples || samples <= 0))
    return;
  flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_RESULT, state->flight_device_type, sequence, timestamp, samples, accepted, outcome);
}

static bool trx_usrp_send_end_of_burst(usrp_state_t *s, int64_t sequence)
{
  if (!s->tx_burst.open)
    return true;
  s->tx_md.end_of_burst = true;
  s->tx_md.start_of_burst = false;
  s->tx_md.has_time_spec = false;
  const uint64_t zero = 0;
  const void *buffers[MAX_WRITE_THREAD_BUFFER_SIZE];
  AssertFatal(s->flight_tx_channels > 0 && s->flight_tx_channels <= MAX_WRITE_THREAD_BUFFER_SIZE,
              "Invalid USRP TX channel count %d\n",
              s->flight_tx_channels);
  for (int channel = 0; channel < s->flight_tx_channels; channel++)
    buffers[channel] = &zero;
  /* UHD pads an empty EOB to one zero sample but returns zero even on timeout.
   * Request that padding explicitly so the return count proves host acceptance.
   * Use the payload sender's existing 0.1 s timeout, with no retry. */
  const bool recording = flight_recorder_enabled();
  if (recording)
    usrp_flight_record_tx_send(s, sequence, INT64_MIN, 1, s->flight_tx_channels);
  try {
    const size_t accepted = s->tx_stream->send(uhd::tx_streamer::buffs_type(buffers, s->flight_tx_channels), 1, s->tx_md, 0.1);
    const bool closed = usrp_tx_burst_close_result(&s->tx_burst, accepted);
    if (recording)
      usrp_flight_record_tx_result(s, sequence, INT64_MIN, 1, accepted, 0);
    return closed;
  } catch (...) {
    usrp_tx_burst_uncertain(&s->tx_burst);
    if (recording)
      usrp_flight_record_tx_result(s, sequence, INT64_MIN, 1, INT64_MIN, 1);
    throw;
  }
}

static void trx_usrp_finish_rx(usrp_state_t *s)
{
  /* finish rx by sending STREAM_MODE_STOP_CONTINUOUS */
  uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS);
  s->rx_stream->issue_stream_cmd(cmd);

  /* collect all remaining samples (not sure if needed) */
  size_t samples;
  uint8_t buf[1024];
  std::vector<void *> buff_ptrs;
  for (size_t i = 0; i < s->usrp->get_rx_num_channels(); i++) buff_ptrs.push_back(buf);
  do {
    samples = s->rx_stream->recv(buff_ptrs, sizeof(buf)/4, s->rx_md);
  } while (samples > 0);
}

// Does the same as removed get_gpio_flags(), except it only handles 1 beam
static int trx_set_beam(openair0_device_t *device, uint16_t *beams, int num_beams, openair0_timestamp_t timestamp)
{
  AssertFatal(beams, "Invalid input for beams %p, vector not present\n", beams);
  AssertFatal(num_beams == 1, "Invalid input for num_beams %d. USRP GPIO don't support multiple beams.\n", num_beams);
  // Take beam_id of first antenna port
  const int ant_port_idx = 0;
  const uint16_t beam_id = beams[ant_port_idx];

  // ctrl_rf() calls this once per slot regardless of whether the beam actually changed;
  // avoid issuing a redundant GPIO write to real hardware when it didn't.
  usrp_state_t *s = (usrp_state_t *)device->priv;
  if (beam_id == s->last_beam_id)
    return 0;
  s->last_beam_id = beam_id;

  uint32_t gpio = 0;
  switch (device->openair0_cfg->gpio_controller) {
    case RU_GPIO_CONTROL_GENERIC:
      AssertFatal(beam_id < 8, "Only 3 bits available for setting beams\n");
      gpio = beam_id | TX_GPIO_CHANGE;
      break;
    case RU_GPIO_CONTROL_INTERDIGITAL:
      // the beam index is written in bits 8-10 of the flags
      // bit 11 enables the gpio programming
      /* the line `gpio = 1024; // hardcoded now for beam32 boresight`
         should be under condition `if (slot % 10 == 0)`, but there is no notion of `slot` in this function
         so I assume that beam ID 1024 is always used regardless of current `slot` */
      gpio = 1024 | TX_GPIO_CHANGE;
      break;
    default:
      AssertFatal(false, "illegal GPIO controller for beam handling %d\n", device->openair0_cfg->gpio_controller);
  }
  // bit 13 enables gpio
  timestamp -= device->openair0_cfg->command_line_sample_advance + device->openair0_cfg->tx_sample_advance;
  // trx_set_beam() can run concurrently with trx_usrp_write_thread() (--usrp-tx-thread-config 1),
  // which writes s->tx_md that cannot be reused here. Instead, create a new time variable
  const uhd::time_spec_t beam_time_spec = uhd::time_spec_t::from_ticks(timestamp, s->sample_rate);

  // push GPIO bits
  s->usrp->set_command_time(beam_time_spec);
  s->usrp->set_gpio_attr(s->gpio_bank, "OUT", gpio, MAN_MASK);
  s->usrp->clear_command_time();
  return 0;
}

static void trx_usrp_write_reset(openair0_thread_t *wt);

static bool usrp_radio_health_monotonic_ns(uint64_t *value)
{
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0 || now.tv_sec < 0 || now.tv_nsec < 0)
    return false;

  const uint64_t seconds = (uint64_t)now.tv_sec;
  if (seconds > UINT64_MAX / UINT64_C(1000000000))
    return false;
  *value = seconds * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
  return true;
}

static bool usrp_radio_health_time_to_ticks(const uhd::time_spec_t &time, double rate, uint64_t *ticks)
{
  if (!std::isfinite(rate) || rate <= 0)
    return false;
  const long long signed_ticks = time.to_ticks(rate);
  if (signed_ticks < 0)
    return false;
  *ticks = (uint64_t)signed_ticks;
  return true;
}

static bool usrp_rx_time_representable(int64_t seconds, double fraction, double rate)
{
  /* UHD converts whole seconds to double for the fractional-rate correction. */
  if (seconds <= -INT64_C(9007199254740992) || seconds >= INT64_C(9007199254740992))
    return false;
  if (!std::isfinite(rate) || rate <= 0.0 || rate >= 0x1p63 || !std::isfinite(fraction) || fraction < 0.0 || fraction >= 1.0)
    return false;
  /* Bound UHD's whole-second multiplication and fractional rounding before
   * to_ticks() performs signed integer arithmetic. */
  const long double bound = (std::fabs((long double)seconds) + 1.0L) * (long double)rate + 1.0L;
  return bound < (long double)INT64_MAX;
}

static bool usrp_rx_timestamp_offset(int64_t origin, int64_t elapsed, bool backwards, int64_t *ticks)
{
  if (elapsed < 0)
    return false;
  return backwards ? !__builtin_sub_overflow(origin, elapsed, ticks) : !__builtin_add_overflow(origin, elapsed, ticks);
}

static bool usrp_rx_timestamp(usrp_state_t *state, const uhd::rx_metadata_t &metadata, size_t received, openair0_timestamp_t *ticks)
{
  const uhd::time_spec_t &time = metadata.time_spec;
  if (!std::isfinite(time.get_frac_secs()) || time.get_frac_secs() < 0.0 || time.get_frac_secs() >= 1.0)
    return false;
  if (!metadata.has_time_spec || received == 0 || !state->rx_time_origin_valid) {
    if (!usrp_rx_time_representable(time.get_full_secs(), time.get_frac_secs(), state->sample_rate))
      return false;
    *ticks = time.to_ticks(state->sample_rate);
    if (received > 0 && *ticks == INT64_MIN)
      return false;
    if (metadata.has_time_spec && received > 0 && time.get_full_secs() >= 0 && *ticks >= 0) {
      state->rx_time_origin_secs = time.get_full_secs();
      state->rx_time_origin_frac = time.get_frac_secs();
      state->rx_time_origin_ticks = *ticks;
      state->rx_time_origin_valid = true;
    }
    return true;
  }

  /* Choose one integer origin per RX stream. Rounding each absolute half-sample
   * time independently can alternate by one sample as floating precision changes. */
  const uhd::time_spec_t origin(state->rx_time_origin_secs, state->rx_time_origin_frac);
  const bool backwards = time < origin;
  const uhd::time_spec_t &later = backwards ? origin : time;
  const uhd::time_spec_t &earlier = backwards ? time : origin;
  int64_t seconds;
  if (__builtin_sub_overflow(later.get_full_secs(), earlier.get_full_secs(), &seconds))
    return false;
  const uhd::time_spec_t elapsed(seconds, later.get_frac_secs() - earlier.get_frac_secs());
  if (!usrp_rx_time_representable(elapsed.get_full_secs(), elapsed.get_frac_secs(), state->sample_rate))
    return false;
  /* UHD's fractional rounding assumes nonnegative input, so convert the positive
   * magnitude even when metadata precedes the origin, then subtract its ticks. */
  if (!usrp_rx_timestamp_offset(state->rx_time_origin_ticks, elapsed.to_ticks(state->sample_rate), backwards, ticks))
    return false;
  return *ticks != INT64_MIN;
}

static void usrp_radio_health_record_sample_rate(usrp_state_t *state,
                                                 radio_health_metric_t hertz_metric,
                                                 radio_health_metric_t microhertz_metric,
                                                 double rate)
{
  if (state->radio_health == NULL)
    return;

  uint64_t rate_microhz;
  if (radio_health_rate_microhz(rate, &rate_microhz))
    radio_health_gauge_set(state->radio_health, microhertz_metric, rate_microhz);

  if (!std::isfinite(rate) || rate <= 0 || rate >= 0x1p64)
    return;
  const uint64_t rate_hz = (uint64_t)rate;
  if ((double)rate_hz == rate)
    radio_health_gauge_set(state->radio_health, hertz_metric, rate_hz);
}

static void usrp_radio_health_record_tx_start(usrp_state_t *state, int requested)
{
  if (state->radio_health == NULL)
    return;

  radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_CALLS, 1);
  if (requested > 0)
    radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_REQUESTED_SAMPLES, (uint64_t)requested);
}

static void usrp_radio_health_record_tx_result(usrp_state_t *state, int requested, int accepted)
{
  if (state->radio_health == NULL)
    return;

  if (accepted > 0)
    radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_ACCEPTED_SAMPLES, (uint64_t)accepted);
  if (accepted != requested)
    radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_SHORT_CALLS, 1);
}

static void usrp_radio_health_record_rx_start(usrp_state_t *state, size_t requested)
{
  if (state->radio_health == NULL)
    return;

  radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_CALLS, 1);
  radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_REQUESTED_SAMPLES, (uint64_t)requested);
}

static int usrp_radio_health_send(usrp_state_t *state,
                                  void **buffers,
                                  int samples,
                                  int channels,
                                  openair0_timestamp_t timestamp,
                                  bool first_packet,
                                  bool last_packet)
{
  /* Empty non-END controls must not consume errors or invalidate the endpoint. */
  if (samples < 0 || (samples == 0 && !last_packet))
    return 0;
  const bool recording = flight_recorder_enabled();
  const int64_t sequence = recording ? state->tx_count : 0;
  /* Async error handling can invalidate the accepted end before planning a close. */
  const bool previous_end_valid = state->tx_burst.end_valid;
  const openair0_timestamp_t previous_end = previous_end_valid ? state->tx_burst.end_timestamp : INT64_MIN;
  bool underflow_trigger = false;
  bool time_error_trigger = false;
  if (state->flight_device_type == USRP_X300_DEV) {
    underflow_trigger = usrp_tx_burst_error(&state->tx_burst, usrp_tx_error_snapshot(&state->tx_underflow));
    time_error_trigger = usrp_tx_burst_error(&state->tx_burst, usrp_tx_error_snapshot(&state->tx_time_error));
  }
  const usrp_tx_burst_plan_t plan = usrp_tx_burst_plan(&state->tx_burst, timestamp, samples, first_packet, last_packet);
  /* A timestamp gap or a current-burst X3xx async error requires a boundary before
   * continuing timed payloads. Do not submit payload after a short EOB send. */
  if (plan.close) {
    if (recording) {
      const int flags = (first_packet ? 1 : 0) | (last_packet ? 2 : 0) | (previous_end_valid ? 4 : 32) | (underflow_trigger ? 8 : 0)
                        | (previous_end_valid && samples > 0 && timestamp != previous_end ? 16 : 0)
                        | (samples == 0 && last_packet ? 64 : 0) | (time_error_trigger ? 128 : 0);
      flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_BURST_BOUNDARY,
                           state->flight_device_type,
                           sequence,
                           previous_end,
                           timestamp,
                           samples,
                           flags);
    }
    if (state->flight_device_type == USRP_X300_DEV && previous_end_valid)
      usrp_tx_burst_note_padding(&state->tx_burst, previous_end);
    if (!trx_usrp_send_end_of_burst(state, sequence))
      return 0;
  }
  /* The EOB padding occupies the old exclusive endpoint. Skip an overlapping
   * request and preserve the absolute timestamp of the next scheduled payload. */
  if (!plan.payload || !usrp_tx_burst_follows_padding(&state->tx_burst, timestamp))
    return 0;
  state->tx_md.has_time_spec = true;
  state->tx_md.start_of_burst = plan.start;
  state->tx_md.end_of_burst = last_packet;
  state->tx_md.time_spec = uhd::time_spec_t::from_ticks(timestamp, state->sample_rate);
  bool send_started = false;
  try {
    if (channels > 1) {
      std::vector<void *> buffer_pointers;
      for (int channel = 0; channel < channels; channel++)
        buffer_pointers.push_back(buffers[channel]);
      usrp_radio_health_record_tx_start(state, samples);
      if (state->radio_health != NULL)
        radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_INFLIGHT, 1);
      if (recording) {
        usrp_flight_record_tx_send(state, sequence, timestamp, samples, channels);
      }
      send_started = true;
      const int accepted = (int)state->tx_stream->send(buffer_pointers, samples, state->tx_md);
      usrp_tx_burst_accepted(&state->tx_burst, timestamp, samples, accepted, last_packet);
      if (recording)
        usrp_flight_record_tx_result(state, sequence, timestamp, samples, accepted, 0);
      if (state->radio_health != NULL)
        radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_INFLIGHT, 0);
      return accepted;
    }
    usrp_radio_health_record_tx_start(state, samples);
    if (state->radio_health != NULL)
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_INFLIGHT, 1);
    if (recording) {
      usrp_flight_record_tx_send(state, sequence, timestamp, samples, channels);
    }
    send_started = true;
    const int accepted = (int)state->tx_stream->send(buffers[0], samples, state->tx_md);
    usrp_tx_burst_accepted(&state->tx_burst, timestamp, samples, accepted, last_packet);
    if (recording)
      usrp_flight_record_tx_result(state, sequence, timestamp, samples, accepted, 0);
    if (state->radio_health != NULL)
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_INFLIGHT, 0);
    return accepted;
  } catch (...) {
    /* Buffer preparation can throw before send; do not invent a UHD result. */
    if (send_started)
      usrp_tx_burst_uncertain(&state->tx_burst);
    if (recording && send_started)
      usrp_flight_record_tx_result(state, sequence, timestamp, samples, INT64_MIN, 1);
    if (state->radio_health != NULL) {
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_INFLIGHT, 0);
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_SEND_EXCEPTIONS, 1);
    }
    throw;
  }
}

static size_t usrp_radio_health_recv(usrp_state_t *state,
                                     const std::vector<void *> &buffers,
                                     size_t samples,
                                     uhd::rx_metadata_t &metadata)
{
  usrp_radio_health_record_rx_start(state, samples);
  if (state->radio_health != NULL)
    radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 1);
  try {
    const size_t received = state->rx_stream->recv(buffers, samples, metadata);
    if (state->radio_health != NULL)
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 0);
    return received;
  } catch (...) {
    if (state->radio_health != NULL)
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 0);
    throw;
  }
}

static size_t usrp_radio_health_recv(usrp_state_t *state, void *buffer, size_t samples, uhd::rx_metadata_t &metadata)
{
  usrp_radio_health_record_rx_start(state, samples);
  if (state->radio_health != NULL)
    radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 1);
  try {
    const size_t received = state->rx_stream->recv(buffer, samples, metadata);
    if (state->radio_health != NULL)
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 0);
    return received;
  } catch (...) {
    if (state->radio_health != NULL)
      radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 0);
    throw;
  }
}

static void usrp_radio_health_record_async_event(usrp_state_t *state, const uhd::async_metadata_t &metadata)
{
  if (state->flight_device_type == USRP_X300_DEV
      && (metadata.event_code == uhd::async_metadata_t::EVENT_CODE_UNDERFLOW
          || metadata.event_code == uhd::async_metadata_t::EVENT_CODE_UNDERFLOW_IN_PACKET
          || metadata.event_code == uhd::async_metadata_t::EVENT_CODE_TIME_ERROR)) {
    uint64_t ticks;
    /* Use the same sample units as the sender's time_spec::from_ticks(). A
     * missing device timestamp cannot identify the affected burst. */
    if (metadata.has_time_spec && usrp_radio_health_time_to_ticks(metadata.time_spec, state->sample_rate, &ticks)) {
      /* A replacement SOB can itself be late. Its TIME_ERROR must request
       * another boundary so later payloads do not retain the failed anchor. */
      usrp_tx_error_mailbox_t *mailbox =
          metadata.event_code == uhd::async_metadata_t::EVENT_CODE_TIME_ERROR ? &state->tx_time_error : &state->tx_underflow;
      usrp_tx_error_publish(mailbox, ticks);
    }
  }
  if (flight_recorder_enabled()) {
    uint64_t device_ticks = 0;
    const bool device_time_valid =
        metadata.has_time_spec
        && usrp_radio_health_time_to_ticks(metadata.time_spec, state->radio_health_tx_sample_rate, &device_ticks)
        && device_ticks <= INT64_MAX;
    const int flags = (metadata.has_time_spec ? 1 : 0) | (device_time_valid ? 2 : 0);
    flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_ASYNC,
                         state->flight_device_type,
                         metadata.event_code,
                         metadata.channel,
                         device_time_valid ? (int64_t)device_ticks : INT64_MIN,
                         flags,
                         0);
  }
  if (state->radio_health == NULL)
    return;

  const uint64_t raw_code = (uint64_t)metadata.event_code;
  radio_health_metric_t metric = RADIO_HEALTH_METRIC_TX_ASYNC_UNKNOWN;
  switch (metadata.event_code) {
    case uhd::async_metadata_t::EVENT_CODE_TIME_ERROR:
      metric = RADIO_HEALTH_METRIC_TX_ASYNC_TIME_ERROR;
      break;
    case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW:
      metric = RADIO_HEALTH_METRIC_TX_ASYNC_UNDERFLOW;
      break;
    case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW_IN_PACKET:
      metric = RADIO_HEALTH_METRIC_TX_ASYNC_UNDERFLOW_IN_PACKET;
      break;
    case uhd::async_metadata_t::EVENT_CODE_SEQ_ERROR:
      metric = RADIO_HEALTH_METRIC_TX_ASYNC_SEQ_ERROR;
      break;
    case uhd::async_metadata_t::EVENT_CODE_SEQ_ERROR_IN_BURST:
      metric = RADIO_HEALTH_METRIC_TX_ASYNC_SEQ_ERROR_IN_BURST;
      break;
    case uhd::async_metadata_t::EVENT_CODE_BURST_ACK:
      metric = RADIO_HEALTH_METRIC_TX_ASYNC_BURST_ACK;
      break;
    default:
      break;
  }
  radio_health_counter_add(state->radio_health, metric, 1);

  uint64_t monotonic_ns;
  if (usrp_radio_health_monotonic_ns(&monotonic_ns)) {
    uint64_t device_ticks = 0;
    const bool device_time_valid =
        metadata.has_time_spec
        && usrp_radio_health_time_to_ticks(metadata.time_spec, state->radio_health_tx_sample_rate, &device_ticks);
    radio_health_observe_tx_async(state->radio_health,
                                  monotonic_ns,
                                  raw_code,
                                  true,
                                  (uint64_t)metadata.channel,
                                  device_time_valid,
                                  device_ticks);
  }
}

static bool usrp_radio_health_async_stop_requested(usrp_state_t *state)
{
  bool stop;
  pthread_mutex_lock(&state->radio_health_async_mutex);
  stop = state->radio_health_async_stop;
  pthread_mutex_unlock(&state->radio_health_async_mutex);
  return stop;
}

static void *usrp_radio_health_async_worker(void *opaque)
{
  usrp_state_t *state = (usrp_state_t *)opaque;
  while (!usrp_radio_health_async_stop_requested(state)) {
    uhd::async_metadata_t metadata;
    bool received = false;
    try {
      received = state->tx_stream->recv_async_msg(metadata, 0.05);
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_ASYNC_POLLS, 1);
      uint64_t monotonic_ns;
      if (usrp_radio_health_monotonic_ns(&monotonic_ns))
        radio_health_gauge_set(state->radio_health, RADIO_HEALTH_METRIC_TX_ASYNC_LAST_POLL_MONO_NS, monotonic_ns);
      if (received) {
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_ASYNC_MESSAGES, 1);
        usrp_radio_health_record_async_event(state, metadata);
      }
    } catch (...) {
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_ASYNC_EXCEPTIONS, 1);
      return NULL;
    }
  }
  return NULL;
}

static void usrp_radio_health_start_async(usrp_state_t *state)
{
  if (state->radio_health == NULL && state->flight_device_type != USRP_X300_DEV)
    return;

  int error = pthread_mutex_init(&state->radio_health_async_mutex, NULL);
  if (error != 0) {
    radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_ASYNC_EXCEPTIONS, 1);
    LOG_W(HW, "USRP radio-health async collector was not started: %s\n", strerror(error));
    return;
  }

  state->radio_health_async_stop = false;
  pthread_attr_t attributes;
  error = pthread_attr_init(&attributes);
  if (error == 0) {
    error = pthread_attr_setinheritsched(&attributes, PTHREAD_EXPLICIT_SCHED);
    if (error == 0)
      error = pthread_attr_setschedpolicy(&attributes, SCHED_OTHER);
    if (error == 0) {
      const struct sched_param scheduling = {.sched_priority = 0};
      error = pthread_attr_setschedparam(&attributes, &scheduling);
    }
    if (error == 0)
      error = pthread_create(&state->radio_health_async_thread, &attributes, usrp_radio_health_async_worker, state);
    pthread_attr_destroy(&attributes);
  }

  if (error != 0) {
    radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_TX_ASYNC_EXCEPTIONS, 1);
    LOG_W(HW, "USRP radio-health async collector was not started: %s\n", strerror(error));
    pthread_mutex_destroy(&state->radio_health_async_mutex);
    return;
  }
  state->radio_health_async_started = true;
}

static void usrp_radio_health_stop_async(usrp_state_t *state)
{
  if (!state->radio_health_async_started)
    return;

  pthread_mutex_lock(&state->radio_health_async_mutex);
  state->radio_health_async_stop = true;
  pthread_mutex_unlock(&state->radio_health_async_mutex);
  pthread_join(state->radio_health_async_thread, NULL);
  pthread_mutex_destroy(&state->radio_health_async_mutex);
  state->radio_health_async_started = false;
}

static void usrp_radio_health_record_rx(usrp_state_t *state,
                                        size_t requested,
                                        size_t received,
                                        const uhd::rx_metadata_t &metadata,
                                        bool timestamp_valid,
                                        openair0_timestamp_t timestamp)
{
  const bool recording = flight_recorder_enabled();
  if (state->radio_health == NULL && !recording)
    return;

  if (state->radio_health != NULL) {
    radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_RETURNED_SAMPLES, (uint64_t)received);
    if (received < requested)
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_SHORT_CALLS, 1);
    if (received == 0)
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ZERO_RETURN_CALLS, 1);

    switch (metadata.error_code) {
      case uhd::rx_metadata_t::ERROR_CODE_NONE:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_NONE, 1);
        break;
      case uhd::rx_metadata_t::ERROR_CODE_TIMEOUT:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_TIMEOUT, 1);
        break;
      case uhd::rx_metadata_t::ERROR_CODE_LATE_COMMAND:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_LATE_COMMAND, 1);
        break;
      case uhd::rx_metadata_t::ERROR_CODE_BROKEN_CHAIN:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_BROKEN_CHAIN, 1);
        break;
      case uhd::rx_metadata_t::ERROR_CODE_OVERFLOW:
        if (!metadata.out_of_sequence)
          radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_OVERFLOW, 1);
        break;
      case uhd::rx_metadata_t::ERROR_CODE_ALIGNMENT:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_ALIGNMENT, 1);
        break;
      case uhd::rx_metadata_t::ERROR_CODE_BAD_PACKET:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_BAD_PACKET, 1);
        break;
      default:
        radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_ERROR_OTHER, 1);
        break;
    }
    if (metadata.out_of_sequence)
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_OUT_OF_SEQUENCE, 1);
  }

  const bool device_time_valid = metadata.has_time_spec && timestamp_valid && timestamp >= 0;
  const uint64_t device_ticks = device_time_valid ? (uint64_t)timestamp : 0;
  if (recording) {
    const bool current_valid = device_time_valid && device_ticks <= INT64_MAX;
    const bool previous_valid = state->radio_health_rx_previous_time_valid && state->radio_health_rx_expected_ticks <= INT64_MAX;
    const bool timestamp_gap =
        device_time_valid && state->radio_health_rx_previous_time_valid && device_ticks != state->radio_health_rx_expected_ticks;
    const bool short_read = received < requested;
    if (timestamp_gap || metadata.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE || short_read || !current_valid) {
      const int flags = (metadata.has_time_spec ? 1 : 0) | (current_valid ? 2 : 0) | (previous_valid ? 4 : 0)
                        | (metadata.out_of_sequence ? 8 : 0) | (short_read ? 16 : 0);
      flight_recorder_emit(FLIGHT_EVENT_RADIO_RX_DISCONTINUITY,
                           state->flight_device_type,
                           current_valid ? (int64_t)device_ticks : INT64_MIN,
                           previous_valid ? (int64_t)state->radio_health_rx_expected_ticks : INT64_MIN,
                           received,
                           metadata.error_code,
                           flags);
    }
  }
  if (device_time_valid && received > 0) {
    if (state->radio_health != NULL && state->radio_health_rx_previous_time_valid
        && device_ticks != state->radio_health_rx_expected_ticks)
      radio_health_counter_add(state->radio_health, RADIO_HEALTH_METRIC_RX_TIMESTAMP_GAPS, 1);
    state->radio_health_rx_expected_ticks = device_ticks + (uint64_t)received;
    state->radio_health_rx_previous_time_valid = true;
  } else if (received > 0) {
    // An empty receive does not advance the expected time of the next sample.
    state->radio_health_rx_previous_time_valid = false;
  }
  if (state->radio_health != NULL)
    radio_health_observe_rx_metadata(state->radio_health, (uint64_t)metadata.error_code, device_time_valid, device_ticks);
}

/*! \brief Terminate operation of the USRP transceiver -- free all associated resources
 * \param device the hardware to use
 */
static void trx_usrp_end(openair0_device_t *device)
{
  if (device == NULL)
    return;

  usrp_state_t *s = (usrp_state_t *)device->priv;

  AssertFatal(s != NULL, "%s() called on uninitialized USRP\n", __func__);
  iqrecorder_end(device);

  LOG_I(HW, "releasing USRP\n");
  if (usrp_tx_thread != 0)
    trx_usrp_write_reset(&device->write_thread);

  /* finish tx and rx */
  /* Teardown owns the state after joining the optional sender. Reserve -1 so
   * it never reads or advances the steady sender's tx_count. */
  trx_usrp_send_end_of_burst(s, -1);
  usrp_radio_health_stop_async(s);
  trx_usrp_finish_rx(s);
  if (s->radio_health != NULL)
    radio_health_close(s->radio_health);
  /* set tx_stream, rx_stream, and usrp to NULL to clear/free them */
  s->tx_stream = NULL;
  s->rx_stream = NULL;
  s->usrp = NULL;
  free(s);
  device->priv = NULL;
  device->trx_start_func = NULL;
  device->trx_get_stats_func = NULL;
  device->trx_reset_stats_func = NULL;
  device->trx_end_func = NULL;
  device->trx_stop_func = NULL;
  device->trx_set_freq_func = NULL;
  device->trx_set_gains_func = NULL;
  device->trx_write_init = NULL;
}

/*! \brief Called to send samples to the USRP RF target
      @param device pointer to the device structure specific to the RF hardware target
      @param timestamp The timestamp at which the first sample MUST be sent
      @param buff Buffer which holds the samples
      @param nsamps number of samples to be sent
      @param antenna_id index of the antenna if the device has multiple antennas
      @param flags flags must be set to true if timestamp parameter needs to be applied
*/
static int trx_usrp_write(openair0_device_t *device,
			  openair0_timestamp_t timestamp,
			  void **buff,
			  int nsamps,
			  int cc,
			  int flags)
{
  int ret=0;
  usrp_state_t *s = (usrp_state_t *)device->priv;
  const openair0_timestamp_t raw_timestamp = timestamp;
  timestamp -= device->openair0_cfg->command_line_sample_advance + device->openair0_cfg->tx_sample_advance;
  if (flight_recorder_enabled()
      && flight_recorder_sample(FLIGHT_SAMPLE_TX_SUBMIT,
                                timestamp,
                                flags != TX_BURST_MIDDLE || timestamp < 0 || raw_timestamp < 0 || nsamps <= 0))
    flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_SUBMIT,
                         device->type,
                         raw_timestamp,
                         timestamp,
                         nsamps,
                         flags,
                         (int64_t)device->openair0_cfg->command_line_sample_advance + device->openair0_cfg->tx_sample_advance);

  radio_tx_burst_flag_t flags_burst = (radio_tx_burst_flag_t) (flags & 0xf);

  int end;
  openair0_thread_t *write_thread = &device->write_thread;
  openair0_write_package_t *write_package = write_thread->write_package;

  AssertFatal( MAX_WRITE_THREAD_BUFFER_SIZE >= cc,"Do not support more than %d cc number\n", MAX_WRITE_THREAD_BUFFER_SIZE);

  bool first_packet_state=false,last_packet_state=false;

    if (flags_burst == TX_BURST_START) {
      //      s->tx_md.start_of_burst = true;
      //      s->tx_md.end_of_burst = false;
      first_packet_state = true;
      last_packet_state  = false;
    } else if (flags_burst == TX_BURST_END) {
      //s->tx_md.start_of_burst = false;
      //s->tx_md.end_of_burst = true;
      first_packet_state = false;
      last_packet_state  = true;
    } else if (flags_burst == TX_BURST_START_AND_END) {
    //  s->tx_md.start_of_burst = true;
    //  s->tx_md.end_of_burst = true;
      first_packet_state = true;
      last_packet_state  = true;
    } else if (flags_burst == TX_BURST_MIDDLE) {
    //  s->tx_md.start_of_burst = false;
    //  s->tx_md.end_of_burst = false;
      first_packet_state = false;
      last_packet_state  = false;
    }
    else if (flags_burst==10) { // fail safe mode
     // s->tx_md.has_time_spec = false;
     // s->tx_md.start_of_burst = false;
     // s->tx_md.end_of_burst = true;
     first_packet_state = false;
     last_packet_state  = true;
    }

    if (usrp_tx_thread == 0) {
      s->tx_count++;

      ret = usrp_radio_health_send(s, buff, nsamps, cc, timestamp, first_packet_state, last_packet_state);
      usrp_radio_health_record_tx_result(s, nsamps, ret);

      if (flight_recorder_enabled() && (ret != nsamps || (s->tx_count & 1023) == 0))
        flight_recorder_emit(FLIGHT_EVENT_RADIO_TX, device->type, timestamp, nsamps, ret, flags, 0);
      if (ret > 0)
        flight_monitor_add(FLIGHT_MONITOR_TX_SAMPLES, (uint64_t)ret);
      if (ret != nsamps) {
        LOG_E(HW, "[xmit] tx samples %d != %d\n", ret, nsamps);
      }
      return ret;
    } else {
      pthread_mutex_lock(&write_thread->mutex_write);

      if (write_thread->count_write >= MAX_WRITE_THREAD_PACKAGE) {
        LOG_W(HW,
              "Buffer overflow, count_write = %d, start = %d end = %d, resetting write package\n",
              write_thread->count_write,
              write_thread->start,
              write_thread->end);
        const uint64_t discarded = (uint64_t)write_thread->count_write;
        if (s->radio_health != NULL) {
          radio_health_counter_add(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_OVERFLOW_DISCARDS, discarded);
          radio_health_gauge_set(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_DEPTH, 0);
        }
        write_thread->end = write_thread->start;
        write_thread->count_write = 0;
        if (flight_recorder_enabled())
          flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_QUEUE, device->type, timestamp, nsamps, 0, 3, discarded);
      }

      end = write_thread->end;
      write_package[end].timestamp = timestamp;
      write_package[end].nsamps = nsamps;
      write_package[end].cc = cc;
      write_package[end].first_packet = first_packet_state;
      write_package[end].last_packet = last_packet_state;
      for (int i = 0; i < cc; i++)
        write_package[end].buff[i] = buff[i];
      write_thread->count_write++;
      write_thread->end = (write_thread->end + 1) % MAX_WRITE_THREAD_PACKAGE;
      if (flight_recorder_enabled()
          && flight_recorder_sample(FLIGHT_SAMPLE_TX_QUEUE,
                                    timestamp,
                                    write_thread->count_write > 1 || nsamps <= 0 || timestamp < 0))
        flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_QUEUE, device->type, timestamp, nsamps, write_thread->count_write, 1, 0);
      if (s->radio_health != NULL) {
        const uint64_t depth = (uint64_t)write_thread->count_write;
        radio_health_counter_add(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_ENQUEUES, 1);
        radio_health_gauge_set(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_DEPTH, depth);
        if (depth > s->radio_health_queue_high_water) {
          s->radio_health_queue_high_water = depth;
          radio_health_gauge_set(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_HIGH_WATER, depth);
        }
      }
      LOG_D(HW, "Signaling TX TS %llu\n", (unsigned long long)timestamp);
      pthread_cond_signal(&write_thread->cond_write);
      pthread_mutex_unlock(&write_thread->mutex_write);
      return nsamps;
    }
}

//-----------------------start--------------------------
/*! \brief Called to send samples to the USRP RF target
      @param device pointer to the device structure specific to the RF hardware target
      @param timestamp The timestamp at which the first sample MUST be sent
      @param buff Buffer which holds the samples
      @param nsamps number of samples to be sent
      @param antenna_id index of the antenna if the device has multiple antennas
      @param flags flags must be set to true if timestamp parameter needs to be applied
*/
void *trx_usrp_write_thread(void * arg)
{
  int ret=0;
  openair0_device_t *device=(openair0_device_t *)arg;
  openair0_thread_t *write_thread = &device->write_thread;
  openair0_write_package_t *write_package = write_thread->write_package;

  usrp_state_t *s;
  int start;
  openair0_timestamp_t timestamp;
  void *buff[MAX_WRITE_THREAD_BUFFER_SIZE];
  int         nsamps;
  int         cc;
  signed char first_packet;
  signed char last_packet;

  printf("trx_usrp_write_thread started on cpu %d\n",sched_getcpu());
  while(1){
    pthread_mutex_lock(&write_thread->mutex_write);
    while (write_thread->count_write == 0) {
      pthread_cond_wait(&write_thread->cond_write,&write_thread->mutex_write); // this unlocks mutex_rxtx while waiting and then locks it again
    }
    if (write_thread->write_thread_exit)
      break;
    VCD_SIGNAL_DUMPER_DUMP_FUNCTION_BY_NAME( VCD_SIGNAL_DUMPER_FUNCTIONS_TRX_WRITE_THREAD, 1 );
    s = (usrp_state_t *)device->priv;
    start = write_thread->start;
    timestamp    = write_package[start].timestamp;
    nsamps = write_package[start].nsamps;
    cc = write_package[start].cc;
    // Keep this request's buffer addresses when the producer reuses its queue slot.
    for (int i = 0; i < cc; i++)
      buff[i] = write_package[start].buff[i];
    first_packet = write_package[start].first_packet;
    last_packet  = write_package[start].last_packet;
    write_thread->start = (write_thread->start + 1)% MAX_WRITE_THREAD_PACKAGE;
    write_thread->count_write--;
    if (flight_recorder_enabled()
        && flight_recorder_sample(FLIGHT_SAMPLE_TX_QUEUE, timestamp, write_thread->count_write > 1 || nsamps <= 0 || timestamp < 0))
      flight_recorder_emit(FLIGHT_EVENT_RADIO_TX_QUEUE, device->type, timestamp, nsamps, write_thread->count_write, 2, 0);
    if (s->radio_health != NULL) {
      radio_health_counter_add(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_DEQUEUES, 1);
      radio_health_gauge_set(s->radio_health, RADIO_HEALTH_METRIC_TX_QUEUE_DEPTH, (uint64_t)write_thread->count_write);
    }
    pthread_mutex_unlock(&write_thread->mutex_write);
    /*if(write_thread->count_write != 0){
      LOG_W(HW,"count write = %d, start = %d, end = %d\n", write_thread->count_write, write_thread->start, write_thread->end);
    }*/

    s->tx_count++;

    ret = usrp_radio_health_send(s, buff, nsamps, cc, timestamp, first_packet, last_packet);
    LOG_D(PHY,
          "usrp_tx_write: tx_count %llu SoB %d, EoB %d, TS %llu\n",
          (unsigned long long)s->tx_count,
          s->tx_md.start_of_burst,
          s->tx_md.end_of_burst,
          (unsigned long long)timestamp);
    usrp_radio_health_record_tx_result(s, nsamps, ret);

    T(T_USRP_TX_ANT0, T_INT(timestamp), T_BUFFER(buff[0], nsamps*4));

    if (flight_recorder_enabled() && (ret != nsamps || (s->tx_count & 1023) == 0))
      flight_recorder_emit(FLIGHT_EVENT_RADIO_TX, device->type, timestamp, nsamps, ret, 0, 1);
    if (ret > 0)
      flight_monitor_add(FLIGHT_MONITOR_TX_SAMPLES, (uint64_t)ret);
    if (ret != nsamps)
      LOG_E(HW, "[xmit] tx samples %d != %d\n", ret, nsamps);
    VCD_SIGNAL_DUMPER_DUMP_VARIABLE_BY_NAME( VCD_SIGNAL_DUMPER_VARIABLES_USRP_SEND_RETURN, ret );
    VCD_SIGNAL_DUMPER_DUMP_FUNCTION_BY_NAME( VCD_SIGNAL_DUMPER_FUNCTIONS_TRX_WRITE_THREAD, 0 );

  }

  return NULL;
}

int trx_usrp_write_init(openair0_device_t *device)
{
  //uhd::set_thread_priority_safe(1.0);
  openair0_thread_t *write_thread = &device->write_thread;
  printf("initializing tx write thread\n");

  write_thread->start              = 0;
  write_thread->end                = 0;
  write_thread->count_write        = 0;
  write_thread->write_thread_exit  = false;
  printf("end of tx write thread\n");
  pthread_mutex_init(&write_thread->mutex_write, NULL);
  pthread_cond_init(&write_thread->cond_write, NULL);
  threadCreate(&write_thread->pthread_write,
               trx_usrp_write_thread,
               (void *)device,
               (char*)"trx_usrp_write_thread",
               -1,
               OAI_PRIORITY_RT_MAX);
  return(0);
}

static void trx_usrp_write_reset(openair0_thread_t *wt) {
  pthread_mutex_lock(&wt->mutex_write);
  wt->count_write = 1;
  wt->write_thread_exit = true;
  pthread_cond_signal(&wt->cond_write);
  pthread_mutex_unlock(&wt->mutex_write);
  void *retval = NULL;
  pthread_join(wt->pthread_write, &retval);
  LOG_I(HW, "stopped USRP write thread\n");
}

//---------------------end-------------------------

/*! \brief Receive samples from hardware.
 * Read \ref nsamps samples from each channel to buffers. buff[0] is the array for
 * the first channel. *ptimestamp is the time at which the first sample
 * was received.
 * \param device the hardware to use
 * \param[out] ptimestamp the time at which the first sample was received.
 * \param[out] buff An array of pointers to buffers for received samples. The buffers must be large enough to hold the number of samples \ref nsamps.
 * \param nsamps Number of samples. One sample is 2 byte I + 2 byte Q => 4 byte.
 * \param antenna_id Index of antenna for which to receive samples
 * \returns the number of sample read
*/
static int trx_usrp_read(openair0_device_t *device, openair0_timestamp_t *ptimestamp, void **buff, int nsamps, int cc)
{
  usrp_state_t *s = (usrp_state_t *)device->priv;
  int samples_received=0;
  openair0_timestamp_t first_received_timestamp = 0;
  openair0_timestamp_t received_timestamp = 0;
  static int read_count = 0;

  samples_received=0;
  while (samples_received != nsamps) {
    const bool waiting_for_first_pps = s->wait_for_first_pps == 1;
    const size_t requested = (size_t)(nsamps - samples_received);
    size_t received;
    if (cc>1) {
      // receive multiple channels (e.g. RF A and RF B)
      std::vector<void *> buff_ptrs;

      for (int i=0; i<cc; i++) buff_ptrs.push_back((void*)((int32_t*)buff[i]+samples_received));
      received = usrp_radio_health_recv(s, buff_ptrs, requested, s->rx_md);
    } else {
      // receive a single channel (e.g. from connector RF A)

      received = usrp_radio_health_recv(s, (void *)((int32_t *)buff[0] + samples_received), requested, s->rx_md);
    }
    const bool timestamp_valid = usrp_rx_timestamp(s, s->rx_md, received, &received_timestamp);
    usrp_radio_health_record_rx(s, requested, received, s->rx_md, timestamp_valid, received_timestamp);
    if (!timestamp_valid) {
      s->rx_count += samples_received + (int)received;
      s->rx_timestamp = 0;
      *ptimestamp = 0;
      return -EOVERFLOW;
    }
    // Return the timestamp of the first sample, even when UHD splits a read across calls.
    if (samples_received == 0 && received > 0)
      first_received_timestamp = received_timestamp;
    if (received > 0)
      s->wait_for_first_pps = 0;
    samples_received += (int)received;
    // Only an empty timeout is expected before the scheduled start. Do not hide a stream error by appending later samples.
    const bool retry_startup_timeout = waiting_for_first_pps && samples_received == 0 && received == 0
                                       && s->rx_md.error_code == uhd::rx_metadata_t::ERROR_CODE_TIMEOUT;
    if (retry_startup_timeout) {
      printf("sleep...\n"); //usleep(100);
      continue;
    }
    if (s->rx_md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE)
      break;
  }

  if (samples_received < nsamps) {
    LOG_E(HW,"[recv] received %d samples out of %d\n",samples_received,nsamps);
  }

  if ( s->rx_md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE)
    LOG_E(HW, "%s\n", s->rx_md.to_pp_string(true).c_str());

  s->rx_count += samples_received;
  if (nsamps == 0 && !usrp_rx_timestamp(s, s->rx_md, 0, &received_timestamp)) {
    s->rx_timestamp = 0;
    *ptimestamp = 0;
    return -EOVERFLOW;
  }
  s->rx_timestamp = samples_received > 0 ? first_received_timestamp : received_timestamp;
  *ptimestamp = s->rx_timestamp;
  if (flight_recorder_enabled()) {
    const bool sampled = flight_recorder_sample_due(&s->flight_rx_calls);
    if (samples_received != nsamps || s->rx_md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE || sampled)
      flight_recorder_emit(FLIGHT_EVENT_RADIO_RX,
                           device->type,
                           *ptimestamp,
                           nsamps,
                           samples_received,
                           s->rx_md.error_code,
                           s->rx_md.has_time_spec);
  }

  if (samples_received == nsamps && s->rx_md.error_code == uhd::rx_metadata_t::ERROR_CODE_NONE)
    flight_monitor_add(FLIGHT_MONITOR_RX_SAMPLES, (uint64_t)samples_received);

  T(T_USRP_RX_ANT0, T_INT(s->rx_timestamp), T_BUFFER(buff[0], samples_received*4));

  recplay_state_t *recPlay=device->recplay_state;

  if (device->openair0_cfg->recplay_mode == RECPLAY_RECORDMODE) { // record mode
    // Copy subframes to memory (later dump on a file)
    // The number of read samples might differ from BELL_LABS_IQ_BYTES_PER_SF
    // The number of read samples is always stored in nbBytes but the record is always of BELL_LABS_IQ_BYTES_PER_SF size
    if (recPlay->nbSamplesBlocks <= device->openair0_cfg->recplay_conf->u_sf_max &&
        recPlay->maxSizeBytes >= (recPlay->currentPtr-(uint8_t *)recPlay->ms_sample) +
        sizeof(iqrec_t) + BELL_LABS_IQ_BYTES_PER_SF) {
      iqrec_t *hdr=(iqrec_t *)recPlay->currentPtr;
      struct timespec trec;
      (void) clock_gettime(CLOCK_REALTIME, &trec);
      hdr->header = BELL_LABS_IQ_HEADER;
      hdr->ts = *ptimestamp;
      hdr->nbBytes = samples_received * 4; // real number of samples bytes
      hdr->tv_sec = trec.tv_sec;        // record secs
      hdr->tv_usec = trec.tv_nsec/1000; // record µsecs
      memcpy(hdr + 1, buff[0], samples_received * 4);
      recPlay->currentPtr+=sizeof(iqrec_t)+BELL_LABS_IQ_BYTES_PER_SF; // record size is constant (BELL_LABS_IQ_BYTES_PER_SF)
      recPlay->nbSamplesBlocks++;
      LOG_D(HW,"recorded %d samples, for TS %lu, shift in buffer %ld nbBytes %d nbSamplesBlocks %d\n", samples_received, hdr->ts, recPlay->currentPtr-(uint8_t *)recPlay->ms_sample, (int)hdr->nbBytes, (int)recPlay->nbSamplesBlocks);
    } else {
      LOG_I(HW, "Recording reaches max iq limit\n");
      iqrecorder_end(device);
      exit(0); // considered "normal exit"
    }
  }
  read_count++;
  LOG_D(HW,"usrp_lib: returning %d samples at ts %lu read_count %d\n", samples_received, *ptimestamp, read_count); 
  return samples_received;
}

/*! \brief Compares two variables within precision
 * \param a first variable
 * \param b second variable
*/
static bool is_equal(double a, double b) {
  return std::fabs(a-b) < std::numeric_limits<double>::epsilon();
}

void *freq_thread(void *arg) {
  openair0_device_t *device=(openair0_device_t *)arg;
  usrp_state_t *s = (usrp_state_t *)device->priv;
  uhd::tune_request_t tx_tune_req(device->openair0_cfg[0].tx_freq[0],
                                  device->openair0_cfg[0].tune_offset);
  uhd::tune_request_t rx_tune_req(device->openair0_cfg[0].rx_freq[0],
                                  device->openair0_cfg[0].tune_offset);
  s->usrp->set_tx_freq(tx_tune_req);
  s->usrp->set_rx_freq(rx_tune_req);
  return NULL;
}
/*! \brief Set frequencies (TX/RX). Spawns a thread to handle the frequency change to not block the calling thread
 * \param device the hardware to use
 * \param openair0_cfg RF frontend parameters set by application
 * \param dummy dummy variable not used
 * \returns 0 in success
 */
int trx_usrp_set_freq(openair0_device_t *device, openair0_config_t *openair0_cfg)
{
  usrp_state_t *s = (usrp_state_t *)device->priv;
  printf("Setting USRP TX Freq %f, RX Freq %f, tune_offset: %f\n", openair0_cfg[0].tx_freq[0], openair0_cfg[0].rx_freq[0], openair0_cfg[0].tune_offset);

  uhd::tune_request_t tx_tune_req(openair0_cfg[0].tx_freq[0], openair0_cfg[0].tune_offset);
  uhd::tune_request_t rx_tune_req(openair0_cfg[0].rx_freq[0], openair0_cfg[0].tune_offset);
  s->usrp->set_tx_freq(tx_tune_req);
  s->usrp->set_rx_freq(rx_tune_req);

  return(0);
}

/*! \brief Set RX frequencies
 * \param device the hardware to use
 * \param openair0_cfg RF frontend parameters set by application
 * \returns 0 in success
 */
int openair0_set_rx_frequencies(openair0_device_t *device, openair0_config_t *openair0_cfg)
{
  usrp_state_t *s = (usrp_state_t *)device->priv;
  uhd::tune_request_t rx_tune_req(openair0_cfg[0].rx_freq[0], openair0_cfg[0].tune_offset);
  printf("In openair0_set_rx_frequencies, freq: %f, tune offset: %f\n",
         openair0_cfg[0].rx_freq[0],  openair0_cfg[0].tune_offset);
  //rx_tune_req.rf_freq_policy = uhd::tune_request_t::POLICY_MANUAL;
  //rx_tune_req.rf_freq = openair0_cfg[0].rx_freq[0];
  s->usrp->set_rx_freq(rx_tune_req);
  return(0);
}

/* This optional interface deliberately does not use the combined legacy gain
 * callback: an RX decision must never change the TX operating point. Channels
 * refer to UHD logical channels after the configured RX/TX subdevice mappings. */
static int usrp_gain_query(void *opaque, radio_gain_direction_t direction, unsigned channel, radio_gain_channel_t *result)
{
  auto *device = static_cast<openair0_device_t *>(opaque);
  if (!device || !device->priv || !result || (direction != RADIO_GAIN_RX && direction != RADIO_GAIN_TX))
    return -1;
  auto *s = static_cast<usrp_state_t *>(device->priv);
  try {
    const bool rx = direction == RADIO_GAIN_RX;
    if (channel >= (rx ? s->usrp->get_rx_num_channels() : s->usrp->get_tx_num_channels()))
      return -1;
    const auto range = rx ? s->usrp->get_rx_gain_range(channel) : s->usrp->get_tx_gain_range(channel);
    if (range.size() != 1)
      return -1; // This ABI describes one contiguous gain range.
    radio_gain_channel_t value = {};
    value.minimum_db = range.start();
    value.maximum_db = range.stop();
    value.step_db = range.step();
    value.reported_db = rx ? s->usrp->get_rx_gain(channel) : s->usrp->get_tx_gain(channel);
    value.frequency_hz = rx ? s->usrp->get_rx_freq(channel) : s->usrp->get_tx_freq(channel);
    value.sample_rate_hz = rx ? s->usrp->get_rx_rate(channel) : s->usrp->get_tx_rate(channel);
    value.bandwidth_hz = rx ? s->usrp->get_rx_bandwidth(channel) : s->usrp->get_tx_bandwidth(channel);
    value.component_full_scale = rx && (device->type == USRP_X300_DEV || device->type == USRP_N300_DEV) ? 8192 : 2048;
    const auto info = rx ? s->usrp->get_usrp_rx_info(channel) : s->usrp->get_usrp_tx_info(channel);
    const char *subdev_key = rx ? "rx_subdev_spec" : "tx_subdev_spec";
    if (!info.has_key("mboard_serial") || !info.has_key(subdev_key))
      return -1;
    const std::string serial = info["mboard_serial"];
    const std::string subdev = info[subdev_key];
    /* Logical channel zero can name RF A or RF B after a subdevice remap.
     * Keep that physical mapping in profile identity, not only the port label. */
    const int identity_length = snprintf(value.identity,
                                         sizeof(value.identity),
                                         "%s:%s:%u:%s",
                                         s->usrp->get_mboard_name().c_str(),
                                         serial.c_str(),
                                         channel,
                                         subdev.c_str());
    const std::string antenna = rx ? s->usrp->get_rx_antenna(channel) : s->usrp->get_tx_antenna(channel);
    const int antenna_length = snprintf(value.antenna, sizeof(value.antenna), "%s", antenna.c_str());
    if (serial.empty() || subdev.empty() || identity_length < 0 || identity_length >= (int)sizeof(value.identity)
        || antenna_length < 0 || antenna_length >= (int)sizeof(value.antenna))
      return -1;
#if UHD_VERSION >= 4000000
    value.power_reference_valid = rx ? s->usrp->has_rx_power_reference(channel) : s->usrp->has_tx_power_reference(channel);
    if (value.power_reference_valid) {
      value.power_reference_dbm = rx ? s->usrp->get_rx_power_reference(channel) : s->usrp->get_tx_power_reference(channel);
      value.power_reference_valid = std::isfinite(value.power_reference_dbm);
    }
#endif
    *result = value;
    return 0;
  } catch (const std::exception &error) {
    LOG_E(HW, "Radio gain capability/readback failed: %s\n", error.what());
    return -1;
  }
}

static int usrp_gain_set(void *opaque, radio_gain_direction_t direction, unsigned channel, double gain_db, double *reported_db)
{
  auto *device = static_cast<openair0_device_t *>(opaque);
  if (!device || !device->priv || !reported_db || !std::isfinite(gain_db))
    return -1;
  auto *s = static_cast<usrp_state_t *>(device->priv);
  try {
    if (direction == RADIO_GAIN_RX) {
      s->usrp->set_rx_gain(gain_db, channel);
      *reported_db = s->usrp->get_rx_gain(channel);
    } else if (direction == RADIO_GAIN_TX) {
      s->usrp->set_tx_gain(gain_db, channel);
      *reported_db = s->usrp->get_tx_gain(channel);
    } else {
      return -1;
    }
    return std::isfinite(*reported_db) ? 0 : -1;
  } catch (const std::exception &error) {
    LOG_E(HW, "Radio gain transaction failed: %s\n", error.what());
    return -1;
  }
}

static int usrp_gain_native_agc(void *opaque, unsigned channel, bool enable)
{
  auto *device = static_cast<openair0_device_t *>(opaque);
  if (!device || !device->priv)
    return -1;
  try {
    auto *s = static_cast<usrp_state_t *>(device->priv);
    if (channel >= s->usrp->get_rx_num_channels())
      return -1;
    try {
      s->usrp->set_rx_agc(enable, channel);
    } catch (const uhd::not_implemented_error &) {
      // UHD throws when the radio has no native AGC. Only disabling it is then a no-op.
      if (enable)
        throw;
      LOG_I(HW, "RX channel %u has no native AGC; retaining manual hardware gain control\n", channel);
    }
    return 0;
  } catch (const std::exception &error) {
    LOG_E(HW, "Native RX AGC selection failed: %s\n", error.what());
    return -1;
  }
}

static int usrp_gain_retune(void *opaque, unsigned rx_channel, unsigned tx_channel, double rx_hz, double tx_hz, double offset_hz)
{
  auto *device = static_cast<openair0_device_t *>(opaque);
  if (!device || !device->priv || !std::isfinite(rx_hz) || !std::isfinite(tx_hz) || !std::isfinite(offset_hz)
      || rx_hz <= 0 || tx_hz <= 0)
    return -1;
  auto *s = static_cast<usrp_state_t *>(device->priv);
  try {
    /* Retain relative gain, not a power reference that could silently change
     * analog gain on retune. Caller has retired every old TX sample first. */
    const double rx_gain = s->usrp->get_rx_gain(rx_channel);
    const double tx_gain = s->usrp->get_tx_gain(tx_channel);
    s->usrp->set_rx_gain(rx_gain, rx_channel);
    s->usrp->set_tx_gain(tx_gain, tx_channel);
    s->usrp->set_rx_freq(uhd::tune_request_t(rx_hz, offset_hz), rx_channel);
    s->usrp->set_tx_freq(uhd::tune_request_t(tx_hz, offset_hz), tx_channel);
    return 0;
  } catch (const std::exception &error) {
    LOG_E(HW, "Radio gain-owner retune failed: %s\n", error.what());
    return -1;
  }
}

static int usrp_gain_device_ticks(void *opaque, double rate_hz, int64_t *ticks)
{
  auto *device = static_cast<openair0_device_t *>(opaque);
  if (!device || !device->priv || !ticks || !std::isfinite(rate_hz) || rate_hz <= 0)
    return -1;
  try {
    *ticks = static_cast<usrp_state_t *>(device->priv)->usrp->get_time_now().to_ticks(rate_hz);
    return 0;
  } catch (const std::exception &error) {
    LOG_E(HW, "Radio gain-owner time query failed: %s\n", error.what());
    return -1;
  }
}

extern "C" const radio_gain_api_t *oai_radio_gain_get_api_v1(uint32_t version, size_t minimum_size)
{
  static const radio_gain_api_t api = {OAI_RADIO_GAIN_ABI,
                                     sizeof(radio_gain_api_t),
                                     usrp_gain_query,
                                     usrp_gain_set,
                                     usrp_gain_native_agc,
                                     usrp_gain_retune,
                                     usrp_gain_device_ticks};
  return version == OAI_RADIO_GAIN_ABI && minimum_size <= sizeof(api) ? &api : nullptr;
}

/*! \brief Set Gains (TX/RX)
 * \param device the hardware to use
 * \param openair0_cfg RF frontend parameters set by application
 * \returns 0 in success
 */
int trx_usrp_set_gains(openair0_device_t *device,
                       openair0_config_t *openair0_cfg)
{
  usrp_state_t *s = (usrp_state_t *)device->priv;
  ::uhd::gain_range_t gain_range_tx = s->usrp->get_tx_gain_range(0);
  s->usrp->set_tx_gain(gain_range_tx.stop()-openair0_cfg[0].tx_gain[0]);
  ::uhd::gain_range_t gain_range = s->usrp->get_rx_gain_range(0);

  // limit to maximum gain
  if (openair0_cfg[0].rx_gain[0]-openair0_cfg[0].rx_gain_offset[0] > gain_range.stop()) {
    LOG_E(HW,"RX Gain 0 too high, reduce by %f dB\n",
          openair0_cfg[0].rx_gain[0]-openair0_cfg[0].rx_gain_offset[0] - gain_range.stop());
    int gain_diff = gain_range.stop() - (openair0_cfg[0].rx_gain[0] - openair0_cfg[0].rx_gain_offset[0]);
    return gain_diff;
  }

  s->usrp->set_rx_gain(openair0_cfg[0].rx_gain[0]-openair0_cfg[0].rx_gain_offset[0]);
  LOG_I(HW,"Setting USRP RX gain to %f (rx_gain %f,gain_range.stop() %f)\n",
        openair0_cfg[0].rx_gain[0]-openair0_cfg[0].rx_gain_offset[0],
        openair0_cfg[0].rx_gain[0],gain_range.stop());
  return(0);
}

/*! \brief Stop USRP
 * \param card refers to the hardware index to use
 */
int trx_usrp_stop(openair0_device_t *device)
{
  UNUSED(device);
  return(0);
}

/*! \brief USRPB210 RX calibration table */
rx_gain_calib_table_t calib_table_b210[] = {
  {3500000000.0,44.0},
  {2660000000.0,49.0},
  {2300000000.0,50.0},
  {1880000000.0,53.0},
  {816000000.0,58.0},
  {-1,0}
};

/*! \brief USRPB210 RX calibration table */
rx_gain_calib_table_t calib_table_b210_38[] = {
  {3500000000.0,44.0},
  {2660000000.0,49.8},
  {2300000000.0,51.0},
  {1880000000.0,53.0},
  {816000000.0,57.0},
  {-1,0}
};

/*! \brief USRPx310 RX calibration table */
rx_gain_calib_table_t calib_table_x310[] = {
  {3500000000.0,77.0},
  {2660000000.0,81.0},
  {2300000000.0,81.0},
  {1880000000.0,82.0},
  {816000000.0,85.0},
  {-1,0}
};

/*! \brief USRPn3xf RX calibration table */
rx_gain_calib_table_t calib_table_n310[] = {
  {3500000000.0,0.0},
  {2660000000.0,0.0},
  {2300000000.0,0.0},
  {1880000000.0,0.0},
  {816000000.0, 0.0},
  {-1,0}
};

/*! \brief Empty RX calibration table */
rx_gain_calib_table_t calib_table_none[] = {
  {3500000000.0,0.0},
  {2660000000.0,0.0},
  {2300000000.0,0.0},
  {1880000000.0,0.0},
  {816000000.0, 0.0},
  {-1,0}
};


/*! \brief Set RX gain offset
 * \param openair0_cfg RF frontend parameters set by application
 * \param chain_index RF chain to apply settings to
 * \returns 0 in success
 */
void set_rx_gain_offset(openair0_config_t *openair0_cfg, int chain_index,int bw_gain_adjust) {
  int i=0;
  // loop through calibration table to find best adjustment factor for RX frequency
  double min_diff = 6e9,diff,gain_adj=0.0;

  if (bw_gain_adjust==1) {
    switch ((int)openair0_cfg[0].sample_rate) {
      case 46080000:
        break;

      case 30720000:
        break;

      case 23040000:
        gain_adj=1.25;
        break;

      case 15360000:
        gain_adj=3.0;
        break;

      case 7680000:
        gain_adj=6.0;
        break;

      case 3840000:
        gain_adj=9.0;
        break;

      case 1920000:
        gain_adj=12.0;
        break;

      default:
        LOG_E(HW,"unknown sampling rate %d\n",(int)openair0_cfg[0].sample_rate);
        //exit(-1);
        break;
    }
  }

  while (openair0_cfg->rx_gain_calib_table[i].freq>0) {
    diff = fabs(openair0_cfg->rx_freq[chain_index] - openair0_cfg->rx_gain_calib_table[i].freq);
    LOG_I(HW,"cal %d: freq %f, offset %f, diff %f\n",
          i,
          openair0_cfg->rx_gain_calib_table[i].freq,
          openair0_cfg->rx_gain_calib_table[i].offset,diff);

    if (min_diff > diff) {
      min_diff = diff;
      openair0_cfg->rx_gain_offset[chain_index] = openair0_cfg->rx_gain_calib_table[i].offset+gain_adj;
    }

    i++;
  }
}

/*! \brief print the USRP statistics
* \param device the hardware to use
* \returns  0 on success
*/
int trx_usrp_get_stats(openair0_device_t *device)
{
  UNUSED(device);
  return(0);
}

/*! \brief Reset the USRP statistics
 * \param device the hardware to use
 * \returns  0 on success
 */
int trx_usrp_reset_stats(openair0_device_t *device)
{
  UNUSED(device);
  return(0);
}

/*! \brief synch the USRP time accross devices using the host clock (ideally syched with PTP, but also NTP works) and assuming all
 * devices are synched by octoclock */
static void usrp_sync_pps(usrp_state_t *s)
{
  // First, wait for PPS.
  uhd::time_spec_t time_last_pps = s->usrp->get_time_last_pps();

  while (time_last_pps == s->usrp->get_time_last_pps()) {
    boost::this_thread::sleep(boost::posix_time::milliseconds(1));
  }

  // get host time
  struct timespec tp;
  if (clock_gettime(CLOCK_TAI, &tp) != 0)
    LOG_W(PHY, "error getting system time\n");
  double tai_sec = (double)tp.tv_sec;

  // set USRP time to host time at next pps
  s->usrp->set_time_next_pps(uhd::time_spec_t(tai_sec));
  LOG_I(HW, "USRP clock set to %f sec\n", tai_sec);
}

extern "C" {
  int device_init(openair0_device_t *device, openair0_config_t *openair0_cfg)
  {
    LOG_I(HW, "openair0_cfg[0].sdr_addrs == '%s'\n", openair0_cfg[0].sdr_addrs);
    LOG_I(HW, "openair0_cfg[0].clock_source == '%d' (internal = %d, external = %d)\n", openair0_cfg[0].clock_source,internal,external);
    usrp_state_t *s ;
    int choffset = 0;

    if ( device->priv == NULL) {
      s=(usrp_state_t *)calloc(1, sizeof(usrp_state_t));
      device->priv=s;
      AssertFatal( s!=NULL,"USRP device: memory allocation failure\n");
      s->last_beam_id = UINT16_MAX;
      usrp_tx_error_init(&s->tx_underflow);
      usrp_tx_error_init(&s->tx_time_error);
    } else {
      LOG_E(HW, "multiple device init detected\n");
      return 0;
    }

    device->host_type = RAU_HOST;
    device->openair0_cfg = openair0_cfg;
    device->trx_start_func = trx_usrp_start;
    device->trx_get_stats_func = trx_usrp_get_stats;
    device->trx_reset_stats_func = trx_usrp_reset_stats;
    device->trx_end_func   = trx_usrp_end;
    device->trx_stop_func  = trx_usrp_stop;
    device->trx_set_freq_func = trx_usrp_set_freq;
    device->trx_set_gains_func   = trx_usrp_set_gains;
    device->trx_write_init = trx_usrp_write_init;


    // hotfix! to be checked later
    //uhd::set_thread_priority_safe(1.0);
    // Initialize USRP device
    int vers=0,subvers=0,subsubvers=0;
    int bw_gain_adjust=0;

    if (device->openair0_cfg->recplay_mode == RECPLAY_RECORDMODE) {
      std::cerr << "USRP device initialized in subframes record mode" << std::endl;
    }

    sscanf(uhd::get_version_string().c_str(),"%d.%d.%d",&vers,&subvers,&subsubvers);
    LOG_I(HW,"UHD version %s (%d.%d.%d)\n",
          uhd::get_version_string().c_str(),vers,subvers,subsubvers);
    std::string args,tx_subdev,rx_subdev;

    if (openair0_cfg[0].sdr_addrs == NULL) {
      args = "type=b200";
    } else {
      args = openair0_cfg[0].sdr_addrs;
      LOG_I(HW,"Checking for USRP with args %s\n",openair0_cfg[0].sdr_addrs);
    }

    uhd::device_addrs_t device_adds = uhd::device::find(args);

    if (device_adds.size() == 0) {
      LOG_E(HW,"No USRP Device Found.\n ");
      free(s);
      return -1;
    } else if (device_adds.size() > 1) {
      LOG_E(HW,"More than one USRP Device Found. Please specify device more precisely in config file.\n");
      free(s);
      return -1;
    }

    std::string type_str, product_str;
    if (args.find("addr0") != std::string::npos) {
      type_str = "type0";
      product_str = "product0";
    }
    else {
      type_str = "type";
      product_str = "product";
    }
    
    LOG_I(HW,"Found USRP %s\n", device_adds[0].get(type_str).c_str());
    double usrp_master_clock;

    if (device_adds[0].get(type_str) == "b200") {
      device->type = USRP_B200_DEV;
      usrp_master_clock = 30.72e6;
      args += boost::str(boost::format(",master_clock_rate=%f") % usrp_master_clock);
      args += ",num_send_frames=256,num_recv_frames=256, send_frame_size=7680, recv_frame_size=7680" ;
    }

    if (device_adds[0].get(type_str) == "n3xx") {
      const std::string product = device_adds[0].get(product_str);
      printf("Found USRP %s\n", product.c_str());
      device->type=USRP_N300_DEV;
      if (product == "n320")
        usrp_master_clock = 245.76e6; // N320 does not support 122.88e6 master clock rate
      else
        usrp_master_clock = 122.88e6;
      args += boost::str(boost::format(",master_clock_rate=%f") % usrp_master_clock);

      if ( 0 != system("sysctl -w net.core.rmem_max=62500000 net.core.wmem_max=62500000") )
        LOG_W(HW,"Can't set kernel parameters for N3x0\n");
    }

    if (device_adds[0].get(type_str) == "x300") {
      printf("Found USRP x300\n");
      device->type=USRP_X300_DEV;
      usrp_master_clock = 184.32e6;
      args += boost::str(boost::format(",master_clock_rate=%f") % usrp_master_clock);

      // USRP recommended: https://files.ettus.com/manual/page_usrp_x3x0_config.html
      if ( 0 != system("sysctl -w net.core.rmem_max=33554432 net.core.wmem_max=33554432") )
        LOG_W(HW,"Can't set kernel parameters for X3xx\n");
    }

    if (device_adds[0].get(type_str) == "x4xx") {
      printf("Found USRP x400\n");
      device->type = USRP_X400_DEV;
      usrp_master_clock = 245.76e6;
      args += boost::str(boost::format(",master_clock_rate=%f") % usrp_master_clock);

      // https://kb.ettus.com/USRP_Host_Performance_Tuning_Tips_and_Tricks
      if (0 != system("sysctl -w net.core.rmem_max=62500000 net.core.wmem_max=62500000"))
        LOG_W(HW, "Can't set kernel parameters for X4x0\n");
    }

    s->usrp = uhd::usrp::multi_usrp::make(args);

  if (device->type==USRP_X300_DEV) {
    openair0_cfg[0].rx_gain_calib_table = calib_table_x310;
    std::cerr << "-- Using calibration table: calib_table_x310" << std::endl;
  }

  if (device->type==USRP_N300_DEV) {
    openair0_cfg[0].rx_gain_calib_table = calib_table_n310;
    std::cerr << "-- Using calibration table: calib_table_n310" << std::endl;
  }

  if (device->type == USRP_X400_DEV) {
    openair0_cfg[0].rx_gain_calib_table = calib_table_none;
    std::cerr << "-- Using calibration table: calib_table_none" << std::endl;
  }


  if (device->type==USRP_N300_DEV || device->type==USRP_X300_DEV || device->type==USRP_X400_DEV) {
    LOG_I(HW,"%s() sample_rate:%u\n", __FUNCTION__, (int)openair0_cfg[0].sample_rate);

    switch ((int)openair0_cfg[0].sample_rate) {
      case 245760000:
        // from usrp_time_offset
        // openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance = 15; // to be checked
        openair0_cfg[0].tx_bw = 200e6;
        openair0_cfg[0].rx_bw = 200e6;
        break;

      case 184320000:
        // from usrp_time_offset
        // openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance = 15; // to be checked
        openair0_cfg[0].tx_bw = 100e6;
        openair0_cfg[0].rx_bw = 100e6;
        break;

      case 122880000:
        // from usrp_time_offset
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 15; //to be checked
        openair0_cfg[0].tx_bw                 = 80e6;
        openair0_cfg[0].rx_bw                 = 80e6;
        break;

      case 92160000:
        // from usrp_time_offset
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 15; //to be checked
        //openair0_cfg[0].tx_bw                 = 80e6;
        //openair0_cfg[0].rx_bw                 = 80e6;
        break;

      case 61440000:
        // from usrp_time_offset
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 15;
        openair0_cfg[0].tx_bw                 = 40e6;
        openair0_cfg[0].rx_bw                 = 40e6;
        break;

      case 46080000:
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 15;
        openair0_cfg[0].tx_bw                 = 40e6;
        openair0_cfg[0].rx_bw                 = 40e6;
        break;

      case 30720000:
        // from usrp_time_offset
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 15;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      case 23040000:
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 15;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      case 15360000:
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 45;
        openair0_cfg[0].tx_bw                 = 10e6;
        openair0_cfg[0].rx_bw                 = 10e6;
        break;

      case 7680000:
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 50;
        openair0_cfg[0].tx_bw                 = 5e6;
        openair0_cfg[0].rx_bw                 = 5e6;
        break;

      case 1920000:
        //openair0_cfg[0].samples_per_packet    = 2048;
        openair0_cfg[0].tx_sample_advance     = 50;
        openair0_cfg[0].tx_bw                 = 1.25e6;
        openair0_cfg[0].rx_bw                 = 1.25e6;
        break;

      default:
        LOG_E(HW,"Error: unknown sampling rate %f\n",openair0_cfg[0].sample_rate);
        exit(-1);
        break;
    }
  }

  if (device->type == USRP_B200_DEV) {
    if ((vers == 3) && (subvers == 9) && (subsubvers>=2)) {
      openair0_cfg[0].rx_gain_calib_table = calib_table_b210;
      bw_gain_adjust=0;
      std::cerr << "-- Using calibration table: calib_table_b210" << std::endl; // Bell Labs info
    } else {
      openair0_cfg[0].rx_gain_calib_table = calib_table_b210_38;
      bw_gain_adjust=1;
      std::cerr << "-- Using calibration table: calib_table_b210_38" << std::endl; // Bell Labs info
    }

    switch ((int)openair0_cfg[0].sample_rate) {
      case 46080000:
        s->usrp->set_master_clock_rate(46.08e6);
        //openair0_cfg[0].samples_per_packet    = 1024;
        openair0_cfg[0].tx_sample_advance     = 164;
        openair0_cfg[0].tx_bw                 = 40e6;
        openair0_cfg[0].rx_bw                 = 40e6;
        break;

      case 30720000:
        s->usrp->set_master_clock_rate(30.72e6);
        //openair0_cfg[0].samples_per_packet    = 1024;
        openair0_cfg[0].tx_sample_advance     = 115;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      case 23040000:
        s->usrp->set_master_clock_rate(23.04e6); //to be checked
        //openair0_cfg[0].samples_per_packet    = 1024;
        openair0_cfg[0].tx_sample_advance     = 113;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      case 15360000:
        s->usrp->set_master_clock_rate(30.72e06);
        //openair0_cfg[0].samples_per_packet    = 1024;
        openair0_cfg[0].tx_sample_advance     = 103;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      case 7680000:
        s->usrp->set_master_clock_rate(30.72e6);
        //openair0_cfg[0].samples_per_packet    = 1024;
        openair0_cfg[0].tx_sample_advance     = 80;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      case 1920000:
        s->usrp->set_master_clock_rate(30.72e6);
        //openair0_cfg[0].samples_per_packet    = 1024;
        openair0_cfg[0].tx_sample_advance     = 40;
        openair0_cfg[0].tx_bw                 = 20e6;
        openair0_cfg[0].rx_bw                 = 20e6;
        break;

      default:
        LOG_E(HW,"Error: unknown sampling rate %f\n",openair0_cfg[0].sample_rate);
        exit(-1);
        break;
    }
  }

  if(openair0_cfg[0].tx_subdev!=NULL){
    LOG_I(HW, "openair0_cfg[0].tx_subdev == %s\n", openair0_cfg[0].tx_subdev);
    tx_subdev = openair0_cfg[0].tx_subdev;
    s->usrp->set_tx_subdev_spec(tx_subdev);
  }

  if(openair0_cfg[0].rx_subdev!=NULL){
    LOG_I(HW, "openair0_cfg[0].rx_subdev == %s\n", openair0_cfg[0].rx_subdev);
    rx_subdev = openair0_cfg[0].rx_subdev;
    s->usrp->set_rx_subdev_spec(rx_subdev);
  }

  for(int i=0; i<((int) s->usrp->get_rx_num_channels()); i++) {
    openair0_config_t *cfg = &openair0_cfg[0];
    if (i < cfg->rx_num_channels) {
      s->usrp->set_rx_rate(cfg->sample_rate, i + choffset);
      uhd::tune_request_t rx_tune_req(cfg->rx_freq[i], cfg->tune_offset);
      s->usrp->set_rx_freq(rx_tune_req, i+choffset);
      set_rx_gain_offset(cfg, i, bw_gain_adjust);
      ::uhd::gain_range_t gain_range = s->usrp->get_rx_gain_range(i+choffset);
      // limit to maximum gain
      double gain = cfg->rx_gain[i] - cfg->rx_gain_offset[i];
      if ( gain > gain_range.stop())  {
        LOG_E(HW, "RX Gain too high, lower by %f dB\n", gain - gain_range.stop());
        gain = gain_range.stop();
      }
      s->usrp->set_rx_gain(gain,i+choffset);
      LOG_I(HW,
            "RX Gain %d %f (%f) => %f (max %f)\n",
            i,
            cfg->rx_gain[i],
            cfg->rx_gain_offset[i],
            cfg->rx_gain[i] - cfg->rx_gain_offset[i],
            gain_range.stop());
    }
  }

  LOG_D(HW, "usrp->get_tx_num_channels() == %zd\n", s->usrp->get_tx_num_channels());
  LOG_D(HW, "openair0_cfg[0].tx_num_channels == %d\n", openair0_cfg[0].tx_num_channels);

  for(int i=0; i<((int) s->usrp->get_tx_num_channels()); i++) {
    ::uhd::gain_range_t gain_range_tx = s->usrp->get_tx_gain_range(i);

    if (i<openair0_cfg[0].tx_num_channels) {
      s->usrp->set_tx_rate(openair0_cfg[0].sample_rate,i+choffset);
      uhd::tune_request_t tx_tune_req(openair0_cfg[0].tx_freq[i],
                                      openair0_cfg[0].tune_offset);
      s->usrp->set_tx_freq(tx_tune_req, i+choffset);
      s->usrp->set_tx_gain(gain_range_tx.stop()-openair0_cfg[0].tx_gain[i],i+choffset);
      LOG_I(HW,"USRP TX_GAIN:%3.2lf gain_range:%3.2lf tx_gain:%3.2lf\n", gain_range_tx.stop()-openair0_cfg[0].tx_gain[i], gain_range_tx.stop(), openair0_cfg[0].tx_gain[i]);
    }
  }

  if (args.find("clock_source") == std::string::npos) {
    if (openair0_cfg[0].clock_source == internal) {
      s->usrp->set_clock_source("internal");
      LOG_I(HW, "Setting clock source to internal\n");
    } else if (openair0_cfg[0].clock_source == external) {
      s->usrp->set_clock_source("external");
      LOG_I(HW, "Setting clock source to external\n");
    } else if (openair0_cfg[0].clock_source == gpsdo) {
      s->usrp->set_clock_source("gpsdo");
      LOG_I(HW, "Setting clock source to gpsdo\n");
    } else {
      LOG_W(HW, "Clock source set neither in usrp_args nor on command line, using default!\n");
    }
  } else {
    if (openair0_cfg[0].clock_source != unset) {
      LOG_W(HW, "Clock source set in both usrp_args and in clock_source, ingnoring the latter!\n");
    }
  }

  if (args.find("time_source") == std::string::npos) {
    if (openair0_cfg[0].time_source == internal) {
      s->usrp->set_time_source("internal");
      LOG_I(HW, "Setting time source to internal\n");
    } else if (openair0_cfg[0].time_source == external) {
      s->usrp->set_time_source("external");
      LOG_I(HW, "Setting time source to external\n");
    } else if (openair0_cfg[0].time_source == gpsdo) {
      s->usrp->set_time_source("gpsdo");
      LOG_I(HW, "Setting time source to gpsdo\n");
    } else {
      LOG_W(HW, "Time source set neither in usrp_args nor on command line, using default!\n");
    }
  } else {
    if (openair0_cfg[0].time_source != unset) {
      LOG_W(HW, "Time source set in both usrp_args and in openair0_cfg[0].time_source, ignoring the latter!\n");
    }
  }

  if (s->usrp->get_clock_source(0) == "gpsdo") {
    s->use_gps = 1;

    if (sync_to_gps(device) == EXIT_SUCCESS) {
      LOG_I(HW, "USRP synced with GPS!\n");
    } else {
      LOG_I(HW, "USRP fails to sync with GPS. Exiting.\n");
      exit(EXIT_FAILURE);
    }
  } else {
    if (s->usrp->get_time_source(0) == "external") {
      usrp_sync_pps(s);
    } else {
      s->usrp->set_time_next_pps(uhd::time_spec_t(0.0));
    }

    if (s->usrp->get_clock_source(0) == "external") {
      if (check_ref_locked(s, 0)) {
        LOG_I(HW, "USRP locked to external reference!\n");
      } else {
        LOG_I(HW, "Failed to lock to external reference. Exiting.\n");
        exit(EXIT_FAILURE);
      }
    }
  }

  // display USRP settings
  LOG_I(HW,"Actual master clock: %fMHz...\n",s->usrp->get_master_clock_rate()/1e6);
  LOG_I(HW,"Actual clock source %s...\n",s->usrp->get_clock_source(0).c_str());
  LOG_I(HW,"Actual time source %s...\n",s->usrp->get_time_source(0).c_str());

  // register custom OAI converters
  int rxshift;
  switch (device->type) {
    case USRP_B200_DEV:
      // AD9361: 12-bit ADC
      rxshift = 4;
      break;
    case USRP_X400_DEV:
      // X410/X440 (Xilinx RFSoC ZU28DR): 12-bit ADC
      rxshift = 4;
      break;
    case USRP_X300_DEV:
    case USRP_N300_DEV:
      // X3xx (ADS62P48): 14-bit ADC
      rxshift = 2;
      break;
    default:
      AssertFatal(1 == 0, "Shouldn't be here\n");
  }
  register_oai_converters(rxshift);

  // create tx & rx streamer
  uhd::stream_args_t stream_args_rx("sc16_oai", "sc16");
  for (int i = 0; i<openair0_cfg[0].rx_num_channels; i++) {
    LOG_I(HW,"setting rx channel %d\n",i+choffset);
    stream_args_rx.channels.push_back(i+choffset);
  }
  s->rx_stream = s->usrp->get_rx_stream(stream_args_rx);

  int samples=openair0_cfg[0].sample_rate;
  int max=s->rx_stream->get_max_num_samps();
  samples/=10000;
  LOG_I(HW,"RF board max packet size %u, size for 100µs jitter %d \n", max, samples);

  if ( samples < max ) {
    stream_args_rx.args["spp"] = str(boost::format("%d") % samples );
  }

  LOG_I(HW,"rx_max_num_samps %zu\n",
        s->rx_stream->get_max_num_samps());

  uhd::stream_args_t stream_args_tx("sc16_oai", "sc16");

  for (int i = 0; i<openair0_cfg[0].tx_num_channels; i++)
    stream_args_tx.channels.push_back(i+choffset);

  s->tx_stream = s->usrp->get_tx_stream(stream_args_tx);
  s->flight_device_type = device->type;
  s->flight_tx_channels = openair0_cfg[0].tx_num_channels;
  s->radio_health = radio_health_register(RADIO_HEALTH_BACKEND_UHD,
                                          (uint32_t)device->type,
                                          RADIO_HEALTH_CAP_TX_SEND | RADIO_HEALTH_CAP_TX_ASYNC
                                              | RADIO_HEALTH_CAP_RX_STREAM | RADIO_HEALTH_CAP_TX_QUEUE);

  /* Setting TX/RX BW after streamers are created due to USRP calibration issue */
  // N310 with UHD >= 4.2.0 has issues with changing the BW, which is a NOP on N310 in earlier versions
  // see also: https://github.com/EttusResearch/uhd/issues/644
  if (device->type != USRP_N300_DEV) {
    for(int i=0; i<((int) s->usrp->get_tx_num_channels()) && i<openair0_cfg[0].tx_num_channels; i++)
      s->usrp->set_tx_bandwidth(openair0_cfg[0].tx_bw,i+choffset);

    for(int i=0; i<((int) s->usrp->get_rx_num_channels()) && i<openair0_cfg[0].rx_num_channels; i++)
      s->usrp->set_rx_bandwidth(openair0_cfg[0].rx_bw,i+choffset);
  }

  /* UHD can coerce the requested rate. Using the nominal rate for actual sample
   * timestamps can introduce periodic one-sample jumps. */
  double common_sample_rate = 0.0;
  for (int i=0; i<openair0_cfg[0].rx_num_channels; i++) {
    LOG_I(HW,"RX Channel %d\n",i);
    const double actual_rx_rate = s->usrp->get_rx_rate(i + choffset);
    if (!std::isfinite(actual_rx_rate) || actual_rx_rate <= 0.0
        || (common_sample_rate > 0.0 && actual_rx_rate != common_sample_rate)) {
      LOG_E(HW,
            "USRP RX channel %d: invalid or inconsistent sample rate, common %.17g Hz, actual %.17g Hz\n",
            i + choffset,
            common_sample_rate,
            actual_rx_rate);
      return -1;
    }
    common_sample_rate = actual_rx_rate;
    LOG_I(HW,"  Actual RX sample rate: %fMSps...\n",actual_rx_rate/1e6);
    if (i == 0) {
      s->radio_health_rx_sample_rate = actual_rx_rate;
      usrp_radio_health_record_sample_rate(s,
                                           RADIO_HEALTH_METRIC_RX_SAMPLE_RATE_HZ,
                                           RADIO_HEALTH_METRIC_RX_SAMPLE_RATE_MICROHZ,
                                           actual_rx_rate);
    }
    LOG_I(HW,"  Actual RX frequency: %fGHz...\n", s->usrp->get_rx_freq(i+choffset)/1e9);
    LOG_I(HW,"  Actual RX gain: %f...\n", s->usrp->get_rx_gain(i+choffset));
    LOG_I(HW,"  Actual RX bandwidth: %fM...\n", s->usrp->get_rx_bandwidth(i+choffset)/1e6);
    LOG_I(HW,"  Actual RX antenna: %s...\n", s->usrp->get_rx_antenna(i+choffset).c_str());
  }

  for (int i=0; i<openair0_cfg[0].tx_num_channels; i++) {
    LOG_I(HW,"TX Channel %d\n",i);
    const double actual_tx_rate = s->usrp->get_tx_rate(i + choffset);
    if (!std::isfinite(actual_tx_rate) || actual_tx_rate <= 0.0
        || (common_sample_rate > 0.0 && actual_tx_rate != common_sample_rate)) {
      LOG_E(HW,
            "USRP TX channel %d: invalid or inconsistent sample rate, common %.17g Hz, actual %.17g Hz\n",
            i + choffset,
            common_sample_rate,
            actual_tx_rate);
      return -1;
    }
    common_sample_rate = actual_tx_rate;
    LOG_I(HW,"  Actual TX sample rate: %fMSps...\n", actual_tx_rate/1e6);
    if (i == 0) {
      s->radio_health_tx_sample_rate = actual_tx_rate;
      usrp_radio_health_record_sample_rate(s,
                                           RADIO_HEALTH_METRIC_TX_SAMPLE_RATE_HZ,
                                           RADIO_HEALTH_METRIC_TX_SAMPLE_RATE_MICROHZ,
                                           actual_tx_rate);
    }
    LOG_I(HW,"  Actual TX frequency: %fGHz...\n", s->usrp->get_tx_freq(i+choffset)/1e9);
    LOG_I(HW,"  Actual TX gain: %f...\n", s->usrp->get_tx_gain(i+choffset));
    LOG_I(HW,"  Actual TX bandwidth: %fM...\n", s->usrp->get_tx_bandwidth(i+choffset)/1e6);
    LOG_I(HW,"  Actual TX antenna: %s...\n", s->usrp->get_tx_antenna(i+choffset).c_str());
    LOG_I(HW,"  Actual TX packet size: %lu\n",s->tx_stream->get_max_num_samps());
  }

  if (common_sample_rate == 0.0) {
    LOG_E(HW, "USRP has no active RX/TX sample rate for timestamp conversion\n");
    return -1;
  }

  std::cout << boost::format("Using Device: %s") % s->usrp->get_pp_string() << std::endl;
  LOG_I(HW,"Device timestamp: %f...\n", s->usrp->get_time_now().get_real_secs());
  device->trx_write_func = trx_usrp_write;
  device->trx_read_func  = trx_usrp_read;
  device->trx_set_beams = (device->openair0_cfg->gpio_controller != RU_GPIO_CONTROL_NONE) ? trx_set_beam : NULL;
  s->sample_rate = common_sample_rate;
  if (s->radio_health != NULL) {
    radio_health_gauge_set(s->radio_health, RADIO_HEALTH_METRIC_TX_SEND_INFLIGHT, 0);
    radio_health_gauge_set(s->radio_health, RADIO_HEALTH_METRIC_RX_RECV_INFLIGHT, 0);
  }
  usrp_radio_health_start_async(s);

  // TODO:
  // init tx_forward_nsamps based usrp_time_offset ex
  if (is_equal(openair0_cfg[0].sample_rate, (double)30.72e6))
    s->tx_forward_nsamps  = 176;

  if (is_equal(openair0_cfg[0].sample_rate, (double)15.36e6))
    s->tx_forward_nsamps = 90;

  if (is_equal(openair0_cfg[0].sample_rate, (double)7.68e6))
    s->tx_forward_nsamps = 50;

  recplay_state_t *recPlay=device->recplay_state;

  if (recPlay != NULL) { // record mode
    recPlay->maxSizeBytes=openair0_cfg[0].recplay_conf->u_sf_max *
                            (sizeof(iqrec_t)+BELL_LABS_IQ_BYTES_PER_SF);
    recPlay->ms_sample = (iqrec_t *)calloc(1, recPlay->maxSizeBytes);
    recPlay->currentPtr= (uint8_t *)recPlay->ms_sample;

    if (recPlay->ms_sample == NULL) {
      std::cerr<< "Memory allocation failed for subframe record or replay mode." << std::endl;
      exit(-1);
    }
  }
  return 0;
}
/*@}*/
}/* extern c */
