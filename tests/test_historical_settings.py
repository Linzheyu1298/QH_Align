import unittest

from historical_settings import capture_grids, model_settings, paper_settings, settings_fingerprint, table4a_score_inputs


class HistoricalInitializationTests(unittest.TestCase):
    def test_frozen_panel_sizes_and_seed_reuse(self):
        for benchmark, board, count in (
            ("robodojo", None, 3), ("robotwin", None, 4), ("robocasa365", None, 1),
            ("robocoliseum", "manip", 1), ("robocoliseum", "robust", 6),
        ):
            for panel in ("B0", "B1"):
                grids = capture_grids(benchmark, board, panel)
                self.assertEqual(len(grids), count)
                for g in grids:
                    self.assertEqual(g["queries_per_grid"], 256)
                    self.assertEqual(sorted(g["pi_O"]), list(range(16)))
                    self.assertEqual(sorted(g["pi_Q"]), list(range(16)))
        grids = capture_grids("robocoliseum", "robust", "B1")
        self.assertEqual({g["latin_seed"] for g in grids}, {713002})
        self.assertEqual({g["q_seed_base"] for g in grids}, {713003})
        self.assertEqual(len({settings_fingerprint(g) for g in grids}), 6)

    def test_casa_has_its_own_b1_seed(self):
        grid = capture_grids("robocasa365", None, "B1")[0]
        self.assertEqual(grid["latin_seed"], 6240102)
        self.assertEqual(grid["noise_seeds"], tuple(range(6240103, 6240119)))

    def test_phase_and_main_scope(self):
        with self.assertRaisesRegex(ValueError, "No archived input group"):
            capture_grids("robodojo", None, "B0", "dojo_task_specific_C")
        grid = capture_grids("robodojo", None, "B0")[0]
        self.assertIsNotNone(model_settings(14, "robodojo", None, grid["contract_phase"])["native_contract"])
        self.assertIsNone(model_settings(14, "robodojo", None, "not_an_archived_phase")["native_contract"])
        self.assertEqual(len(paper_settings("fig6")), 4)
        self.assertNotIn("s5_s6", paper_settings("main"))

    def test_archived_main_transfer_initialization(self):
        values = paper_settings("table4a", require_complete=True)["table4a"]
        self.assertEqual(values["direction_member_ids"], {
            "twin_to_col_m": (1, 4, 5, 10, 28),
            "col_m_to_twin": (1, 4, 5, 10, 28),
            "dojo_to_casa": (1, 4, 16, 29),
            "dojo_to_col_m": (1, 4, 5, 10),
        })
        self.assertEqual(values["exact_score_binding"]["member"], "outputs/model_inputs.csv")
        pools, directions = table4a_score_inputs()
        self.assertEqual(directions, [
            ("Twin", "Coliseum M"), ("Coliseum M", "Twin"),
            ("Dojo", "Casa365"), ("Dojo", "Coliseum M"),
        ])
        self.assertEqual(pools["Twin"][28]["downstream"], 66.8)
        self.assertEqual(pools["Coliseum M"][28]["U"], 0.9944138597845036)
        self.assertNotIn(16, pools["Coliseum M"])
        self.assertNotIn("U", pools["Dojo"][10])

    def test_returned_settings_do_not_mutate_the_archive(self):
        value = capture_grids("robocasa365", None, "B0")
        value[0]["observations"].clear()
        self.assertEqual(len(capture_grids("robocasa365", None, "B0")[0]["observations"]), 16)


if __name__ == "__main__":
    unittest.main()
