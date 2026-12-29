import os
import subprocess
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from melt.helpers import MeltComponentFactories, decoded_sample_times_ms
from melt.test_regional_placement_unit import edited_mapping, validate
from twotone.tools.melt.melt_common import AudioStreamRef, VideoStreamRef
from twotone.tools.melt.source_aligner import AlignmentGroup


class RegionalAudioTest(MeltComponentFactories, unittest.TestCase):
    def test_splice_impulses_and_coverage_on_the_absolute_output_clock(self):
        for tempo, fill, delay in ((1, False, 0), (1, True, 0), (Fraction(24, 25), False, 120),
                                   (Fraction(25, 24), True, 120)):
            with self.subTest(tempo=tempo, fill=fill, delay=delay):
                self._check_splices(tempo, fill, delay)

    def test_base_fill_is_silent_where_the_base_track_has_no_audio(self):
        self._check_splices(1, True, 0, base_window=(30, 4370))
        self._check_splices(1, True, 120, base_window=(30, 4370))

    def test_rates_above_the_aac_limit_are_cut_on_the_encoded_grid(self):
        self._check_splices(1, True, 0, rate=192000, codec="flac", encoded_rate=96000)
        self._check_splices(Fraction(24, 25), False, 120, rate=176400, codec="flac", encoded_rate=88200)

    def _check_splices(self, tempo, fill, delay, *, rate=44100, codec="aac", encoded_rate=None, base_window=(0, 4400)):
        aligner = self._make_source_aligner()
        aligner.fill_audio_gaps = fill
        root = aligner.workspace.root
        match = edited_mapping()
        plan = validate(match)
        regions = tuple(r._replace(source_start=r.source_start * tempo, source_end=r.source_end * tempo)
                        for r in plan.regions)
        plan = plan._replace(tempo=Fraction(tempo), regions=regions,
                             gaps=tuple(g._replace(start_ms=(g.start_ms[0], g.start_ms[1] * tempo),
                                                   end_ms=(g.end_ms[0], g.end_ms[1] * tempo)) for g in plan.gaps))

        def media(name, times, duration, offset, codec):
            pcm = np.zeros(round(duration * rate / 1000), dtype=np.int16)
            for time in times:
                pcm[round((time - offset) * rate / 1000)] = 30000
            path = os.path.join(root, name + ".mkv")
            wavfile.write(path + ".wav", rate, pcm)
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:d=5:r=25",
                "-itsoffset", str(offset / 1000), "-i", path + ".wav", "-c:v", "ffv1", "-c:a", codec, path,
            ], check=True)
            return path

        base = media("base", [60, 400, 2050, 3140, 4250], base_window[1] - base_window[0], base_window[0], "flac")
        # Mark both flanks of every splice and both removed intervals.
        source_times = [300, 970, 1100, 1230, 2170, 2230, 3170, 3220, 3270, 4200]
        source = media("source", [t * tempo for t in source_times], round(4240 * tempo) - delay, delay, codec)
        group = AlignmentGroup(
            file_ids={base: 1, source: 2}, base_video=VideoStreamRef(base, 0, 0, None),
            base_audio=AudioStreamRef(base, 1, 1, "eng"), base_duration_ms=4400,
            files_details={source: {"tracks": {"video": [{"tid": 0, "ffprobe_stream_index": 0}]}}},
            aligned_sources={source: match}, placements={source: plan},
        )
        with patch.object(aligner.timeline, "decode_audio_stream_to_flac",
                          wraps=aligner.timeline.decode_audio_stream_to_flac) as decode:
            result = aligner.patch_audio(group, AudioStreamRef(source, 1, 1, "pol"))
        self.assertEqual([call.args[0].path for call in decode.call_args_list], [source, base] if fill else [source])
        rate = encoded_rate or rate
        self.assertEqual(result.transformation, "regional")
        self.assertAlmostEqual(result.timeline_start_ms, 0 if fill else delay / tempo, delta=1)
        samples = np.frombuffer(subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", result.stream.path, "-f", "f32le", "-",
        ]), dtype="<f4")
        expected = [300, 970, 1030, 1970, 2130, 3070, 3210, 4140]
        if fill:
            expected.extend([2050, 3140, 4250])
            if delay:
                expected.append(60)
        # Compare absolute positions, excluding every other impulse and any
        # duplicated samples or unintended base audio in shared intervals.
        peaks = np.flatnonzero(np.abs(samples) > 0.1)
        groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > rate // 100) + 1)
        times = decoded_sample_times_ms(result.stream.path, 0, rate, len(samples))
        actual = [result.timeline_start_ms + times[g[np.argmax(np.abs(samples[g]))]] for g in groups if len(g)]
        np.testing.assert_allclose(actual, sorted(expected), atol=1.5)
