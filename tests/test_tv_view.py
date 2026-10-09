import unittest

from src.data_parser import SkillCorner
from src.defense_animation import tv_view_polygon


class TVViewTests(unittest.TestCase):
    def setUp(self):
        self.projection = dict(x_top_left=-20, y_top_left=30,
                               x_bottom_left=-10, y_bottom_left=-30,
                               x_bottom_right=10, y_bottom_right=-30,
                               x_top_right=20, y_top_right=30)

    def test_orientation_matches_pitch_for_both_team_directions(self):
        points = tv_view_polygon(self.projection, 1)
        self.assertEqual(points, [dict(x=-30, y=-20), dict(x=30, y=-10),
                                  dict(x=30, y=10), dict(x=-30, y=20)])
        self.assertEqual(tv_view_polygon(self.projection, -1),
                         [dict(x=-p['x'], y=-p['y']) for p in points])

    def test_missing_corner_does_not_create_footprint(self):
        self.assertIsNone(tv_view_polygon(None, 1))
        for value in [None, float('nan'), float('inf')]:
            self.assertIsNone(tv_view_polygon(dict(self.projection, x_top_left=value), 1))

    def test_camera_is_preserved_even_when_ball_is_missing(self):
        row = dict(period=1, frame=17, timestamp='00:01.7', ball_data=None,
                   image_corners_projection=self.projection)
        parsed = SkillCorner._ball_record(row)
        self.assertEqual(parsed['image_corners_projection'], self.projection)
        self.assertIsNone(parsed['x'])


if __name__ == '__main__':
    unittest.main()
