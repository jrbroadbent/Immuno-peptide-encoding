"""
Tests for data preprocesssing
"""

import pytest 
import pandas as pd
from benchmark.utils.data_preprocessing import query_tcell_epitope, query_uniprot, filter, remove_repeats, create_fasta, group_by_seqid, process_parent_iri



@pytest.fixture 
def filter_mock_data():
    data = pd.DataFrame({
        "linear_sequence_length": [11, 10, 9, 10],
        "mhc_allele_resolution": ["2 chain", "class", "2 chain", "2 chain"],
        "assay_description": ["51 chromium<br/>cytotoxicity<br/><strong>Positive</strong>", 
                              "multimer/tetramer<br/>qualitative binding<br/><strong>Positive</strong>", 
                              "51 chromium<br/>cytotoxicity<br/><strong>negative</strong>", 
                              "ELISPOT<br/>IFNg release<br/><strong>Positive</strong>"]
    })
    return data


class Test_data_preprocessing:

    def test_remove_repeats_collapses_duplicates(self):
        mock_data = pd.DataFrame({
            "linear_sequence": ["KLEDLERDL", "KLEDLERDL", "KLEDLERDL", "APIWPYEILY"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-B*44:03", "HLA-A*02:01", "HLA-B*35:01"],
            "immunogenicity": ["Positive", "Positive", "Positive", "Negative"]
        })
        processed_dataset = remove_repeats(mock_data).reset_index(drop=True)
        correct_dataset = pd.DataFrame({
            "linear_sequence": ["KLEDLERDL", "KLEDLERDL", "APIWPYEILY"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-B*44:03", "HLA-B*35:01"],
            "immunogenicity": ["Positive", "Positive", "Negative"]
        })
        assert (processed_dataset == correct_dataset).all().all() 

    def test_remove_repeats_drops_all_conflicting_duplicates(self):
        mock_data = pd.DataFrame({
            "linear_sequence": ["KLEDLERDL", "AEWPTFNVGW", "KLEDLERDL", "APIWPYEILY"],
            "mhc_restriction": ["HLA-A*02:01", "HLA-B*44:03", "HLA-A*02:01", "HLA-B*35:01"],
            "immunogenicity": ["Positive", "Positive", "Negative", "Negative"]
        })
        processed_dataset = remove_repeats(mock_data).reset_index(drop=True)
        correct_dataset = pd.DataFrame({
            "linear_sequence": ["AEWPTFNVGW", "APIWPYEILY"],
            "mhc_restriction": ["HLA-B*44:03", "HLA-B*35:01"],
            "immunogenicity": ["Positive", "Negative"]
        })
        assert (processed_dataset == correct_dataset).all().all() 

    def test_filter_removes_out_of_range_lengths(self, filter_mock_data):
        processed_dataset = filter(filter_mock_data).reset_index(drop=True)
        correct_dataset = pd.DataFrame({
            "linear_sequence_length": [9, 10],
            "mhc_allele_resolution": ["2 chain", "2 chain"],
            "assay_description": ["51 chromium<br/>cytotoxicity<br/><strong>negative</strong>", 
                                    "ELISPOT<br/>IFNg release<br/><strong>Positive</strong>"],
            "immunogenicity": ["negative", "Positive"]
        })
        test_col = "linear_sequence_length"
        assert (processed_dataset[test_col] == correct_dataset[test_col]).all().all()

    def test_filter_removes_non_two_chain_resolution(self, filter_mock_data):
        processed_dataset = filter(filter_mock_data).reset_index(drop=True)
        correct_dataset = pd.DataFrame({
            "linear_sequence_length": [9, 10],
            "mhc_allele_resolution": ["2 chain", "2 chain"],
            "assay_description": ["51 chromium<br/>cytotoxicity<br/><strong>negative</strong>", 
                                    "ELISPOT<br/>IFNg release<br/><strong>Positive</strong>"],
            "immunogenicity": ["negative", "Positive"]
        })
        test_col = "mhc_allele_resolution"
        assert (processed_dataset[test_col] == correct_dataset[test_col]).all().all()

    def test_filter_derives_immunogenicity_from_assay_description(self, filter_mock_data):
        processed_dataset = filter(filter_mock_data).reset_index(drop=True)
        correct_dataset = pd.DataFrame({
            "linear_sequence_length": [9, 10],
            "mhc_allele_resolution": ["2 chain", "2 chain"],
            "assay_description": ["51 chromium<br/>cytotoxicity<br/><strong>negative</strong>", 
                                    "ELISPOT<br/>IFNg release<br/><strong>Positive</strong>"],
            "immunogenicity": ["negative", "Positive"]
        })
        test_col = ["assay_description", "immunogenicity"]
        assert (processed_dataset[test_col] == correct_dataset[test_col]).all().all()
