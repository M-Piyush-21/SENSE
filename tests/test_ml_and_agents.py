"""Tests for saved ML models, occupied/unoccupied predictions, and AI agents."""

from __future__ import annotations

import joblib

from ml.agents import LearningAgent, SimpleReflexAgent
from ml.config import FEATURE_COLUMNS, MODELS_DIR, TRAIN_FILE
from ml.preprocessing import extract_features_and_target, load_occupancy_dataset


def test_saved_models_load_and_predict() -> None:
    train_df = load_occupancy_dataset(TRAIN_FILE)
    occ_row = train_df[(train_df["Occupancy"] == 1) & (train_df["CO2"] > 900)].iloc[0][FEATURE_COLUMNS].to_frame().T
    empty_row = train_df[train_df["Occupancy"] == 0].iloc[0][FEATURE_COLUMNS].to_frame().T

    for key in ["logistic_regression", "knn_unscaled", "knn_scaled", "decision_tree"]:
        pipe = joblib.load(MODELS_DIR / f"{key}.joblib")
        assert int(pipe.predict(occ_row)[0]) == 1
        assert int(pipe.predict(empty_row)[0]) == 0


def test_reflex_agent_rules() -> None:
    agent = SimpleReflexAgent(light_threshold=350.0, co2_threshold=750.0)
    occ = agent.predict_one({"Light": 450.0, "CO2": 900.0})
    empty = agent.predict_one({"Light": 0.0, "CO2": 440.0})
    sunlight_fp = agent.predict_one({"Light": 500.0, "CO2": 430.0})

    assert occ.prediction == 1
    assert empty.prediction == 0
    assert sunlight_fp.prediction == 1
    assert "Rule 1" in sunlight_fp.rule_or_explanation


def test_learning_agent_prediction_and_critic(tmp_path) -> None:
    pipe = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    fb_file = tmp_path / "feedback.jsonl"
    agent = LearningAgent(pipeline=pipe, model_name="logistic_regression", feedback_path=fb_file)

    train_df = load_occupancy_dataset(TRAIN_FILE)
    occ_sample = train_df[(train_df["Occupancy"] == 1) & (train_df["CO2"] > 900)].iloc[0][FEATURE_COLUMNS].to_dict()
    empty_sample = train_df[train_df["Occupancy"] == 0].iloc[0][FEATURE_COLUMNS].to_dict()

    res_occ = agent.predict_one(occ_sample)
    res_empty = agent.predict_one(empty_sample)
    assert res_occ["prediction"] == 1
    assert res_occ["probability"] > 0.5
    assert res_empty["prediction"] == 0
    assert res_empty["probability"] < 0.5

    critic = agent.critic_evaluate(occ_sample, 1)
    assert critic["correct"] is True

    agent.record_verified_feedback(occ_sample, 1)
    assert len(agent.load_verified_feedback()) == 1

    X_train, y_train = extract_features_and_target(train_df)
    retrain_out = agent.controlled_retrain(X_train, y_train)
    assert retrain_out["retrained"] is True
    assert retrain_out["feedback_count"] == 1
