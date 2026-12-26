import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from matplotlib.figure import Figure
from PIL import Image

from resistance_curves.report import draw_force_diagram, draw_pivot_check, draw_rail_check, stroke_viewport


class LandmarkReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.photo = Path(tmp.name) / "pose.png"
        self.output = Path(tmp.name) / "review.png"
        Image.new("RGB", (100, 100), "gray").save(self.photo)

    def ghost(self, mechanism, poses):
        observation = {"mechanism": mechanism, "poses": poses}
        with patch.object(Figure, "savefig", autospec=True) as save:
            draw_pivot_check(observation, {"mechanism": mechanism},
                             [self.photo] * len(poses), self.output)
        ax = save.call_args.args[0].axes[0]
        segments = [list(zip(line.get_xdata(), line.get_ydata())) for line in ax.lines]
        return ax.texts[0].get_text(), segments

    def test_linked_lever_registers_two_separate_shafts(self):
        poses = [dict(pivot=[300, 180], grip=[600, 580], lever_pivot=[170, 480],
                      rod_upper=[450, 380], rod_lower=[230, 560], plates=[290, 640]),
                 dict(pivot=[300, 180], grip=[700, 480], lever_pivot=[170, 480],
                      rod_upper=[500, 330], rod_lower=[250, 540], plates=[330, 600])]
        title, segments = self.ghost("linked_lever", poses)
        self.assertIn("rg=1.000", title)
        self.assertIn("rp=1.000", title)
        self.assertIn([(170, 480), (290, 640)], segments)
        self.assertIn([(450, 380), (230, 560)], segments)
        self.assertNotIn([(300, 180), (290, 640)], segments)

    def test_model_ghost_leaves_the_top_grip_visible_without_refitting_its_render(self):
        poses = [dict(pivot=[400, 400], grip=[410, 2], plates=[700, 500]),
                 dict(pivot=[400, 400], grip=[2, 390], plates=[500, 100])]
        obs = dict(mechanism="lever", poses=poses, model_source={"source": "axial reconstruction"})
        with patch.object(Figure, "savefig", autospec=True) as save, \
                patch("resistance_curves.photometric.refine_pivot_photometric") as refine:
            draw_pivot_check(obs, {"mechanism": "lever"}, [self.photo] * 2, self.output)
        refine.assert_not_called()
        ax = save.call_args.args[0].axes[0]
        self.assertIn("Model", ax.texts[0].get_text())
        bottom, top = ax.get_ylim()
        self.assertGreater(poses[0]["grip"][1], top + .1 * (bottom - top))

    def test_cam_ghost_registers_both_axes_and_pull_line(self):
        poses = [
            dict(pivot=[500, 650], plates=[700, 650], cam_pivot=[500, 300],
                 grip=[600, 300], pull_toward=[600, 200], belt_load=[650, 650], belt_cam=[550, 300]),
            # The camera shifts by (12, 8) and the two arms turn by different amounts.
            dict(pivot=[512, 658], plates=[672, 538], cam_pivot=[512, 308],
                 grip=[512, 208], pull_toward=[432, 148], belt_load=[632, 568], belt_cam=[562, 308]),
        ]
        title, segments = self.ghost("belt_cam", poses)
        self.assertIn("rg=1.000", title)
        self.assertIn("rp=1.000", title)
        self.assertIn([(500, 300), (500, 200)], segments)
        self.assertIn([(500, 200), (420, 140)], segments)
        self.assertIn([(620, 560), (550, 300)], segments)
        self.assertIn([(500, 650), (660, 530)], segments)

    def test_ghost_shows_visible_hub_and_secondary_load(self):
        poses = [
            dict(pivot=[400, 400], grip=[600, 400], plates=[500, 400],
                 observed_plate_center=[550, 380], secondary_plates=[400, 300]),
            dict(pivot=[410, 410], grip=[410, 210], plates=[410, 310],
                 observed_plate_center=[460, 290], secondary_plates=[310, 410]),
        ]
        _, segments = self.ghost("lever", poses)
        self.assertIn([(450, 380), (450, 280)], segments)
        self.assertIn([(400, 400), (300, 400)], segments)
        with patch.object(Figure, "savefig", autospec=True) as save:
            draw_force_diagram(poses[0], "lever", self.photo, self.output,
                               stroke=poses, pose_meta={"axle_inclination_deg": 7.7})
        ax = save.call_args.args[0].axes[0]
        paths = [list(zip(line.get_xdata(), line.get_ydata()))
                 for line in ax.lines if line.get_linestyle() == ":"]
        self.assertIn([(550, 380), (450, 280)], paths)
        self.assertIn([(400, 300), (300, 400)], paths)
        labels = {t.get_text() for t in ax.texts}
        self.assertTrue({"m₁g cos α", "m₂g cos α"} <= labels)

    def test_empty_station_has_a_marker_but_no_gravity_arrow(self):
        pose = dict(pivot=[400, 400], grip=[800, 400], plates=[640, 500],
                    secondary_plates=[540, 200])
        for share, station, label in ((0, "plates", "m₁g"), (1, "secondary_plates", "m₂g")):
            with patch.object(Figure, "savefig", autospec=True) as save, \
                    patch("resistance_curves.report._arrow") as arrows:
                draw_force_diagram(pose, "lever", self.photo, self.output,
                                   pose_meta={"secondary_plate_fraction": share}, review_zoom=True)
            labels = {t.get_text() for t in save.call_args.args[0].axes[0].texts}
            self.assertIn("Empty sleeve", labels)
            self.assertEqual(labels & {"m₁g", "m₂g"}, {label})
            self.assertCountEqual([c.args[1] for c in arrows.call_args_list],
                                  [pose["grip"], pose[station]])

    def test_sled_ghost_registers_two_hubs_and_pad_to_both_guide_ends(self):
        poses = [
            dict(rail_low=[100, 550], rail_high=[400, 150], grip=[150, 400],
                 plates=[200, 500], secondary_plates=[300, 450]),
            dict(rail_low=[150, 375], rail_high=[300, 175], grip=[205, 260],
                 plates=[230, 310], secondary_plates=[280, 285]),
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            draw_rail_check(poses, [self.photo] * 2, self.output)
        ax = save.call_args.args[0].axes[0]
        segments = [list(zip(line.get_xdata(), line.get_ydata())) for line in ax.lines]
        self.assertIn([(200, 500), (260, 420)], segments)
        self.assertIn([(300, 450), (360, 370)], segments)
        self.assertIn([(150, 400), (210, 320)], segments)
        with patch.object(Figure, "savefig", autospec=True) as save:
            draw_force_diagram(poses[1], "sled", self.photo, self.output, stroke=poses, review_zoom=True)
        main, *zooms = save.call_args.args[0].axes
        self.assertEqual(len([line for line in main.lines if line.get_linestyle() == ":"]), 3)
        self.assertEqual({ax.get_title() for ax in zooms},
                         {"Plates hub zoom", "Second stack", "Contact", "Rail low", "Rail high"})

    def test_review_zooms_leave_hardware_visible(self):
        pose = dict(pivot=[500, 500], plates=[780, 120], observed_plate_center=[850, 100],
                    grip=[200, 320], pull_toward=[240, 450])
        with patch.object(Figure, "savefig", autospec=True) as save:
            draw_force_diagram(pose, "lever", self.photo, self.output, review_zoom=True)
        main, *details = save.call_args.args[0].axes
        self.assertIn("Mount", [t.get_text() for t in main.texts])
        zooms = {ax.get_title(): ax for ax in details}
        for title, key in [("Plates hub zoom", "observed_plate_center"), ("Pivot", "pivot"),
                           ("Mount", "grip"), ("Pull line", "pull_toward")]:
            ax = zooms[title]
            self.assertGreaterEqual(ax.get_position().x0, main.get_position().x1)
            self.assertEqual(list(ax.collections[0].get_offsets()[0]), pose[key])

    def test_shared_view_preserves_position_and_scale_at_both_extremes(self):
        poses = [dict(pivot=[450, 400], plates=[300, 990], grip=[100, 25]),
                 dict(pivot=[450, 400], plates=[950, 450], grip=[750, 650])]
        bounds = [(80, 10, 500, 1000), (410, 350, 980, 710)]
        viewport = stroke_viewport(poses, bounds)
        transforms = []
        for pose in poses:
            with patch.object(Figure, "savefig", autospec=True) as save:
                draw_force_diagram(pose, "lever", self.photo, self.output,
                                   viewport=viewport, stroke=poses)
            ax = save.call_args.args[0].axes[0]
            ax.apply_aspect()
            transforms.append(ax.transData.get_matrix().tolist())
        self.assertEqual(transforms[0], transforms[1])

    def test_force_arrows_remain_physical_at_frame_edges(self):
        pose = dict(pivot=[600, 400], plates=[300, 990], grip=[100, 25])
        with patch.object(Figure, "savefig", autospec=True) as save, \
                patch("resistance_curves.report._arrow") as arrows:
            draw_force_diagram(pose, "lever", None, self.output, pose_index=1)
        main = save.call_args.args[0].axes[0]
        bottom, top = main.get_ylim()
        _, plate, weight, *_ = arrows.call_args_list[0].args
        _, grip, effort, *_ = arrows.call_args_list[1].args
        self.assertEqual(weight[0], plate[0])
        self.assertLess(plate[1], weight[1])
        self.assertLess(weight[1], bottom)
        self.assertGreater(effort[1], top + .11 * (bottom - top))
        radius = [a - b for a, b in zip(grip, pose["pivot"])]
        self.assertAlmostEqual(sum(r * (f - g) for r, f, g in zip(radius, effort, grip)), 0)
        self.assertEqual(main.get_aspect(), 1)
