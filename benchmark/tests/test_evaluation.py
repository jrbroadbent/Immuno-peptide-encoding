import pytest 
import pandas as pd
from pathlib import Path
import torch 
from torch.utils.data import random_split
import optuna
import optunahub
from benchmark.encoders.OHE import ohe_encode_dataset
from benchmark.models.model_defs import OHE_separateCNN
from benchmark.main import ImmunoDataset, objective 

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class Test_model_evaluation: 

    def test_optuna_hyperparam_optim_executes(self):
        model = OHE_separateCNN

        OHE_dataset = ohe_encode_dataset()
        data = ImmunoDataset(OHE_dataset)
        train_data, _ = random_split(data, [0.01, 0.99])

        module = optunahub.load_module(package="samplers/auto_sampler")
        study = optuna.create_study(study_name="hyperparam_optim_test_run", sampler=module.AutoSampler(), direction='minimize')
        study.optimize(lambda trial: objective(trial, model, train_data), n_trials=10)

        assert sorted(study.best_params) == ['batch_size', 'lr', 'p', 'patience']