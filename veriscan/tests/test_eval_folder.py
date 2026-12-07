from ml.eval.eval_folder import build_summary


def test_folder_summary_counts_uncertain_and_reports_filtered_separately() -> None:
    rows = [
        {
            "folder": "real_unedited",
            "ai_label": "real",
            "manip_label": "authentic",
        },
        {
            "folder": "ai_generated",
            "ai_label": "uncertain",
            "manip_label": "manipulated",
        },
        {
            "folder": "edited",
            "ai_label": "real",
            "manip_label": "authentic",
        },
        {
            "folder": "filtered",
            "ai_label": "ai_generated",
            "manip_label": "manipulated",
        },
    ]

    summary = build_summary(rows)

    assert "| AI-generated: real_unedited vs ai_generated | 2 | 1 | 0 | 1 | 100.0% | 50.0% |" in summary
    assert "| Manipulation: real_unedited vs edited | 2 | 1 | 1 | 0 | 50.0% | 50.0% |" in summary
    assert "| Manipulation: real_unedited vs filtered | 2 | 2 | 0 | 0 | 100.0% | 100.0% |" in summary
