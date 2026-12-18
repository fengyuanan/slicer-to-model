import math
import unittest
from xml.etree import ElementTree as ET

from ultrasound.plus_fcal import summarize_frames


def frame(index, *errors):
    node = ET.Element('Frame', Index=str(index), SegmentationStatus='OK' if errors else 'Failed')
    points = ET.SubElement(node, 'ReprojectionError3DList')
    for name, error in zip('ABC', errors):
        ET.SubElement(points, 'ReprojectionError3D', WireName=name, ErrorMm=str(error))
    return node


class FcalTest(unittest.TestCase):
    def test_large_error_only_excluded_from_official_statistics(self):
        frames = [frame(0, 24, 1, 2), frame(1), frame(2, 3, 4, 5),
                  frame(3, 6, 7, 8), frame(4, 9, 10, 11)]
        result, _ = summarize_frames(frames)
        self.assertEqual(result['failed_frames'], [1])
        self.assertEqual(result['valid_frames'], 4)
        trimmed = result['lowest_95_percent']
        self.assertEqual(trimmed['points'], 11)
        self.assertEqual(trimmed['mean_mm'], 6)
        self.assertAlmostEqual(trimmed['stddev_mm'], math.sqrt(10))
        full = result['all_points']
        self.assertEqual(full['points'], 12)
        self.assertEqual(full['mean_mm'], 7.5)
        self.assertAlmostEqual(full['rms_mm'], math.sqrt(1082 / 12))
        self.assertEqual((full['max_mm'], full['max_frame'], full['max_wire']), (24, 0, 'A'))

    def test_keep_nearest_point_count(self):
        frames = [frame(i, 1, 2, 3) for i in range(3)]
        result, _ = summarize_frames(frames)
        self.assertEqual(result['lowest_95_percent']['points'], 9)

    def test_incomplete_successful_frame_cannot_reduce_denominator(self):
        with self.assertRaises(ValueError):
            summarize_frames([frame(0, 1, 2, 3), frame(1, 4, 5)])
