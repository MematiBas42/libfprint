/*
 * Tests of the elanpress driver against a simulated sensor
 * Copyright (C) 2026 Furkan Şahin
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/* The driver is compiled in with its USB calls replaced by a simulated 80x80
 * sensor that takes 26 ms per frame, like a real 04f3:0c4f. Fingers are
 * synthetic: ridges with minutiae, plus texture tuned so that images yield
 * about as many keypoints and as much contrast as real ones do. That makes
 * the tests good for how the driver reacts to a finger that lands, slides,
 * rests or lifts, and no good for measuring error rates. */

#define FP_COMPONENT "elanpress"

#include "drivers_api.h"

#include <math.h>

static void sim_submit (FpiUsbTransfer        *transfer,
                        guint                  timeout_ms,
                        GCancellable          *cancellable,
                        FpiUsbTransferCallback callback,
                        gpointer               user_data);

/* called for every image that is about to be compared or enrolled */
static gdouble count_image_quality (const guint8 *img,
                                    unsigned int  size);

static inline gboolean
sim_succeed (void)
{
  return TRUE;
}

#define fpi_usb_transfer_submit sim_submit
#define fpi_usb_transfer_submit_sync(transfer, timeout_ms, error) sim_succeed ()
#define g_usb_device_claim_interface(...) sim_succeed ()
#define g_usb_device_release_interface(...) sim_succeed ()
#define fpi_device_get_usb_device(dev) (NULL)
#include "drivers/elanpress-match.h"
#define elanpress_image_quality count_image_quality
#include "drivers/elanpress.c"
#undef elanpress_image_quality
#undef fpi_usb_transfer_submit

#define SENSOR 80
#define SKIN 320

/* === synthetic fingers === */

typedef struct
{
  float px[SKIN][SKIN];
} Finger;

/* blurred noise with a standard deviation of amount: pores, uneven ridges */
static void
finger_add_texture (Finger *f, GRand *r, int radius, double amount)
{
  static float a[SKIN][SKIN], b[SKIN][SKIN];
  double mean = 0, var = 0;
  int side = 2 * radius + 1;

  for (int y = 0; y < SKIN; y++)
    for (int x = 0; x < SKIN; x++)
      a[y][x] = g_rand_double_range (r, -1, 1);

  for (int pass = 0; pass < 3; pass++)
    {
      for (int y = 0; y < SKIN; y++)
        for (int x = 0; x < SKIN; x++)
          {
            double sum = 0;

            for (int j = -radius; j <= radius; j++)
              for (int i = -radius; i <= radius; i++)
                sum += a[(y + j + SKIN) % SKIN][(x + i + SKIN) % SKIN];
            b[y][x] = sum / (side * side);
          }
      memcpy (a, b, sizeof (a));
    }

  for (int y = 0; y < SKIN; y++)
    for (int x = 0; x < SKIN; x++)
      mean += a[y][x] / (SKIN * SKIN);
  for (int y = 0; y < SKIN; y++)
    for (int x = 0; x < SKIN; x++)
      var += (a[y][x] - mean) * (a[y][x] - mean) / (SKIN * SKIN);
  for (int y = 0; y < SKIN; y++)
    for (int x = 0; x < SKIN; x++)
      f->px[y][x] += amount * (a[y][x] - mean) / sqrt (var);
}

static Finger *
finger_new (guint32 seed)
{
  g_autoptr(GRand) r = g_rand_new_with_seed (seed);
  Finger *f = g_new (Finger, 1);
  double minutia_x[90], minutia_y[90], warp_x[6], warp_y[6], warp_phase[6];
  double core_x = SKIN / 2 + g_rand_double_range (r, -30, 30), core_y = SKIN * .7;

  for (int i = 0; i < 90; i++)
    {
      minutia_x[i] = g_rand_double_range (r, 0, SKIN);
      minutia_y[i] = g_rand_double_range (r, 0, SKIN);
    }
  for (int i = 0; i < 6; i++)
    {
      warp_x[i] = g_rand_double_range (r, -.03, .03);
      warp_y[i] = g_rand_double_range (r, -.03, .03);
      warp_phase[i] = g_rand_double_range (r, 0, 2 * G_PI);
    }

  for (int y = 0; y < SKIN; y++)
    for (int x = 0; x < SKIN; x++)
      {
        /* ridges 9 pixels apart; every minutia is a dislocation in them */
        double phase = hypot (x - core_x, (y - core_y) * .8) * 2 * G_PI / 9;

        for (int i = 0; i < 6; i++)
          phase += 1.5 * sin (warp_x[i] * x + warp_y[i] * y + warp_phase[i]);
        for (int i = 0; i < 90; i++)
          phase += (i % 2 ? 1 : -1) * atan2 (y - minutia_y[i], x - minutia_x[i]);
        f->px[y][x] = .5 + .3 * cos (phase);
      }

  finger_add_texture (f, r, 1, .12);
  finger_add_texture (f, r, 3, .12);
  return f;
}

static double
finger_sample (const Finger *f, double x, double y)
{
  int ix = CLAMP ((int) x, 0, SKIN - 2), iy = CLAMP ((int) y, 0, SKIN - 2);
  double a = CLAMP (x - ix, 0, 1), b = CLAMP (y - iy, 0, 1);

  return (f->px[iy][ix] * (1 - a) + f->px[iy][ix + 1] * a) * (1 - b) +
         (f->px[iy + 1][ix] * (1 - a) + f->px[iy + 1][ix + 1] * a) * b;
}

/* === what the finger does, and what the sensor sees of it === */

/* at time t (in seconds) the finger's (x, y) is over the sensor's corner; it
 * moves in a straight line to the next key. No finger lifts it. */
typedef struct
{
  double        t, x, y;
  const Finger *finger;
} Key;

static Finger *owner, *stranger;
static const Key *script;
static guint script_len;
static gint64 script_start;
static double drift;
static int images_scored;

static double
script_now (void)
{
  return (g_get_monotonic_time () - script_start) / (double) G_USEC_PER_SEC;
}

static const Finger *
script_eval (double t, double *x, double *y, double *radius)
{
  guint i = 0, land;

  if (script_len == 0 || t < script[0].t)
    return NULL;
  while (i + 1 < script_len && script[i + 1].t <= t)
    i++;
  if (!script[i].finger)
    return NULL;

  *x = script[i].x;
  *y = script[i].y;
  if (i + 1 < script_len && script[i + 1].finger)
    {
      double a = (t - script[i].t) / (script[i + 1].t - script[i].t);

      *x += a * (script[i + 1].x - *x);
      *y += a * (script[i + 1].y - *y);
    }

  /* contact spreads over the sensor in the first 120 ms */
  for (land = i; land > 0 && script[land - 1].finger; land--)
    ;
  *radius = 12 + 60 * MIN (1, (t - script[land].t) / .12);
  return script[i].finger;
}

static void
sim_render (guint16 *raw, double t)
{
  for (int cx = 0; cx < SENSOR; cx++)
    for (int cy = 0; cy < SENSOR; cy++)
      {
        double v = 3000 + 4 * cx + 3 * cy + drift + g_random_double_range (-12, 12);

        /* four instants of the exposure, for motion blur */
        for (int k = 0; k < 4; k++)
          {
            double x, y, radius;
            const Finger *f = script_eval (t - .026 * k / 4, &x, &y, &radius);

            if (f && hypot (cx - SENSOR / 2, cy - SENSOR / 2) < radius)
              v += (600 + 3600 * finger_sample (f, x + cx, y + cy)) / 4;
          }
        raw[cy + cx * SENSOR] = (guint16) v;
      }
}

/* === simulated USB === */

typedef struct
{
  FpiUsbTransfer        *transfer;
  GCancellable          *cancellable;
  FpiUsbTransferCallback callback;
  gpointer               user_data;
} SimJob;

static gboolean
sim_complete (gpointer data)
{
  g_autofree SimJob *job = data;
  FpiUsbTransfer *transfer = job->transfer;
  GError *error = NULL;

  if (job->cancellable && g_cancellable_is_cancelled (job->cancellable))
    error = g_error_new_literal (G_IO_ERROR, G_IO_ERROR_CANCELLED, "cancelled");
  else if (transfer->endpoint == ELANPRESS_EP_IMG_IN)
    sim_render ((guint16 *) transfer->buffer, script_now ());
  else if (transfer->endpoint == ELANPRESS_EP_CMD_IN)
    transfer->buffer[0] = transfer->buffer[2] = SENSOR;

  transfer->actual_length = transfer->length;
  job->callback (transfer, transfer->device, job->user_data, error);
  fpi_usb_transfer_unref (transfer);
  return G_SOURCE_REMOVE;
}

static void
sim_submit (FpiUsbTransfer *transfer, guint timeout_ms, GCancellable *cancellable,
            FpiUsbTransferCallback callback, gpointer user_data)
{
  SimJob *job = g_new (SimJob, 1);

  *job = (SimJob){ transfer, cancellable, callback, user_data };
  g_timeout_add (transfer->endpoint == ELANPRESS_EP_IMG_IN ? 26 : 0,
                 sim_complete, job);
}

/* === fixture === */

static FpDevice *device;
/* the finger every test uses, and the same after three other prints */
static GPtrArray *one_print, *four_prints;

static gdouble
count_image_quality (const guint8 *img, unsigned int size)
{
  images_scored++;
  return elanpress_image_quality (img, size);
}

static void
play (const Key *keys, guint n_keys, double from)
{
  script = keys;
  script_len = n_keys;
  script_start = g_get_monotonic_time () - from * G_USEC_PER_SEC;
  images_scored = 0;
}

static void
device_open (void)
{
  g_autoptr(GError) error = NULL;

  fp_device_open_sync (device, NULL, &error);
  g_assert_no_error (error);
}

static void
device_close (void)
{
  g_autoptr(GError) error = NULL;

  fp_device_close_sync (device, NULL, &error);
  g_assert_no_error (error);
}

/* what fprintd restarting does: nothing is remembered */
static void
device_renew (void)
{
  g_clear_object (&device);
  device = g_object_new (fpi_device_elanpress_get_type (), NULL);
}

static FpPrint *
enroll (const Finger *finger, double x, double y)
{
  g_autoptr(GRand) r = g_rand_new_with_seed (7);
  g_autoptr(GError) error = NULL;
  Key keys[2 * 24];
  FpPrint *print;

  for (int i = 0; i < 24; i++)
    {
      keys[2 * i] = (Key){ .1 + i * .8, x + g_rand_double_range (r, -9, 9),
                           y + g_rand_double_range (r, -9, 9), finger };
      keys[2 * i + 1] = (Key){ .45 + i * .8, 0, 0, NULL };
    }

  play (keys, G_N_ELEMENTS (keys), 0);
  print = fp_device_enroll_sync (device, fp_print_new (device), NULL, NULL, NULL, &error);
  script_len = 0;
  g_assert_no_error (error);
  return print;
}

static gboolean
cancel_cb (gpointer cancellable)
{
  g_cancellable_cancel (cancellable);
  return G_SOURCE_REMOVE;
}

/* returns whether the finger was recognized; fails if nothing came of it */
static gboolean
identify (GPtrArray *prints)
{
  g_autoptr(GCancellable) cancellable = g_cancellable_new ();
  g_autoptr(FpPrint) match = NULL;
  g_autoptr(GError) error = NULL;
  guint timeout = g_timeout_add_seconds (8, cancel_cb, cancellable);

  fp_device_identify_sync (device, prints, cancellable, NULL, NULL,
                           &match, NULL, &error);
  g_assert_no_error (error);
  g_source_remove (timeout);
  g_test_message ("%s after %.3f s, %d image(s)", match ? "match" : "no match",
                  script_now (), images_scored);
  script_len = 0;
  return match != NULL;
}

#define PLAY(...) \
  const Key keys[] = { __VA_ARGS__ }; \
  play (keys, G_N_ELEMENTS (keys), 0)

/* prints are enrolled around this spot */
#define SPOT 100, 100
#define LIFT 0, 0, NULL

/* === tests === */

static void
test_rest (void)
{
  PLAY ({ .5, 102, 98, owner }, { 1.5, LIFT });
  g_assert_true (identify (one_print));
  g_assert_cmpint (images_scored, ==, 1);
}

static void
test_rest_last_print (void)
{
  PLAY ({ .5, 102, 98, owner }, { 1.5, LIFT });
  g_assert_true (identify (four_prints));
}

static void
test_tap (void)
{
  PLAY ({ .5, 101, 101, owner }, { .72, LIFT });
  g_assert_true (identify (one_print));
}

static void
test_slide_in (void)
{
  PLAY ({ .5, 40, 160, owner }, { 1.0, 104, 97, owner }, { 2.2, 104, 97, owner }, { 2.21, LIFT });
  g_assert_true (identify (one_print));
}

/* pauses where nothing is enrolled, then slides to where something is */
static void
test_rest_then_slide (void)
{
  PLAY ({ .5, 40, 160, owner }, { 1.0, 40, 160, owner }, { 1.4, 103, 98, owner },
        { 2.6, 103, 98, owner }, { 2.61, LIFT });
  g_assert_true (identify (one_print));
  g_assert_cmpint (images_scored, ==, 2);
}

static void
test_stranger_rest (void)
{
  PLAY ({ .5, SPOT, stranger }, { 4, SPOT, stranger }, { 4.01, LIFT });
  g_assert_false (identify (four_prints));
  g_assert_cmpint (images_scored, ==, 1);
}

/* a touch must not turn into an unlimited number of attempts */
static void
test_stranger_slides (void)
{
  PLAY ({ .5, 60, 140, stranger }, { 1.0, 60, 140, stranger },
        { 1.4, 120, 90, stranger }, { 1.9, 120, 90, stranger },
        { 2.2, 160, 60, stranger }, { 2.6, 160, 60, stranger },
        { 2.9, 100, 120, stranger }, { 6, 100, 120, stranger }, { 6.01, LIFT });
  g_assert_false (identify (four_prints));
  g_assert_cmpint (images_scored, <=, 1 + ELANPRESS_RESAMPLE_MAX);
}

static void
test_stranger_never_rests (void)
{
  PLAY ({ .5, 60, 140, stranger }, { 1.5, 120, 60, stranger }, { 2.5, 60, 60, stranger },
        { 3.5, 140, 140, stranger }, { 6, 60, 60, stranger }, { 6.01, LIFT });
  g_assert_false (identify (four_prints));
  g_assert_cmpint (images_scored, <=, 1 + ELANPRESS_RESAMPLE_MAX);
}

/* the first frame ever taken shows a finger, which lifts before it can be
 * imaged */
static void
test_background_first_open (void)
{
  const Key keys[] = {
    { -1, SPOT, owner }, { .09, SPOT, owner }, { .1, LIFT },
    { 1, 103, 99, owner }, { 2, LIFT },
  };

  device_close ();
  device_renew ();
  play (keys, G_N_ELEMENTS (keys), 0);
  device_open ();
  g_assert_true (identify (one_print));
  g_assert_cmpint (images_scored, ==, 1);
}

/* the finger is there before the sensor is, and stays: no lift needed */
static void
test_background_resting_finger (void)
{
  const Key keys[] = { { -1, 103, 99, owner }, { 4, 103, 99, owner }, { 4.01, LIFT } };

  device_close ();
  device_renew ();
  play (keys, G_N_ELEMENTS (keys), 0);
  device_open ();
  g_assert_true (identify (one_print));
  g_assert_cmpint (images_scored, ==, 1);
}

/* the same with a finger that is still sliding into place */
static void
test_background_sliding_finger (void)
{
  const Key keys[] = {
    { -.2, 40, 160, owner }, { .5, 103, 99, owner }, { 4, 103, 99, owner }, { 4.01, LIFT },
  };

  device_close ();
  device_renew ();
  play (keys, G_N_ELEMENTS (keys), 0);
  device_open ();
  g_assert_true (identify (one_print));
}

/* a stranger's finger is turned down, and leaves no trace for the next press */
static void
test_background_resting_stranger (void)
{
  const Key before[] = { { -1, SPOT, stranger }, { 4, SPOT, stranger }, { 4.01, LIFT } };

  device_close ();
  device_renew ();
  play (before, G_N_ELEMENTS (before), 0);
  device_open ();
  g_assert_false (identify (four_prints));
  {
    PLAY ({ 1, 103, 99, owner }, { 2, LIFT });
    g_assert_true (identify (one_print));
  }
}

/* a finger still rests on the sensor when fprintd claims it again */
static void
test_background_reopen (void)
{
  const Key keys[] = { { 0, SPOT, stranger }, { 5, SPOT, stranger }, { 5.01, LIFT } };

  device_close ();
  play (keys, G_N_ELEMENTS (keys), .5);
  device_open ();
  g_assert_false (identify (one_print));
}

/* an old background would make an empty sensor read as touched */
static void
test_background_expires (void)
{
  device_close ();
  drift = 1600;
  FPI_DEVICE_ELANPRESS (device)->background_time -=
    (ELANPRESS_BG_MAX_AGE_S + 1) * G_USEC_PER_SEC;
  device_open ();
  {
    PLAY ({ .5, 102, 98, owner }, { 1.5, LIFT });
    g_assert_true (identify (one_print));
  }
}

int
main (int argc, char **argv)
{
  g_autoptr(FpDeviceClass) device_class = NULL;
  int result;

  g_test_init (&argc, &argv, NULL);

  /* there is no USB device to construct the driver with */
  device_class = g_type_class_ref (fpi_device_elanpress_get_type ());
  device_class->type = FP_DEVICE_TYPE_VIRTUAL;

  owner = finger_new (1);
  stranger = finger_new (2);
  one_print = g_ptr_array_new_with_free_func (g_object_unref);
  four_prints = g_ptr_array_new_with_free_func (g_object_unref);

  device_renew ();
  device_open ();
  g_ptr_array_add (four_prints, enroll (stranger, 20, 20));
  g_ptr_array_add (four_prints, enroll (stranger, 210, 210));
  g_ptr_array_add (four_prints, enroll (owner, 220, 20));
  g_ptr_array_add (four_prints, enroll (owner, SPOT));
  g_ptr_array_add (one_print, g_object_ref (g_ptr_array_index (four_prints, 3)));

  g_test_add_func ("/elanpress/owner/rest", test_rest);
  g_test_add_func ("/elanpress/owner/rest-last-print", test_rest_last_print);
  g_test_add_func ("/elanpress/owner/tap", test_tap);
  g_test_add_func ("/elanpress/owner/slide-in", test_slide_in);
  g_test_add_func ("/elanpress/owner/rest-then-slide", test_rest_then_slide);
  g_test_add_func ("/elanpress/stranger/rest", test_stranger_rest);
  g_test_add_func ("/elanpress/stranger/slides", test_stranger_slides);
  g_test_add_func ("/elanpress/stranger/never-rests", test_stranger_never_rests);
  g_test_add_func ("/elanpress/background/first-open", test_background_first_open);
  g_test_add_func ("/elanpress/background/resting-finger", test_background_resting_finger);
  g_test_add_func ("/elanpress/background/sliding-finger", test_background_sliding_finger);
  g_test_add_func ("/elanpress/background/resting-stranger", test_background_resting_stranger);
  g_test_add_func ("/elanpress/background/reopen", test_background_reopen);
  g_test_add_func ("/elanpress/background/expires", test_background_expires);
  result = g_test_run ();

  device_close ();
  g_clear_object (&device);
  g_ptr_array_unref (one_print);
  g_ptr_array_unref (four_prints);
  g_free (owner);
  g_free (stranger);
  return result;
}
