from __future__ import annotations

import logging
import os

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier

from popv import settings
from popv.algorithms._base_algorithm import BaseAlgorithm


class Random_Forest(BaseAlgorithm):
    """
    Class to compute Random forest classifier.

    Parameters
    ----------
    batch_key
        Key in obs field of adata for batch information.
        Default is "_batch_annotation".
    labels_key
        Key in obs field of adata for cell-type information.
        Default is "_labels_annotation".
    layer_key
        Key in layers field of adata used for classification. By default uses 'X' (log1p10K).
    result_key
        Key in obs in which celltype annotation results are stored.
        Default is "popv_rf_prediction".
    enable_cuml
        Enable cuml, which currently doesn't support weighting. Default to popv.settings.cuml.
    classifier_dict
        Dictionary to supply non-default values for RF classifier. Options at :class:`sklearn.ensemble.RandomForestClassifier`.
    """

    def __init__(
        self,
        batch_key: str | None = "_batch_annotation",
        labels_key: str | None = "_labels_annotation",
        layer_key: str | None = None,
        result_key: str | None = "popv_rf_prediction",
        enable_cuml: bool = settings.cuml,
        classifier_dict: str | None = {},
    ) -> None:
        super().__init__(
            batch_key=batch_key,
            labels_key=labels_key,
            result_key=result_key,
        )
        self.layer_key = layer_key
        self.classifier_dict = {
            "class_weight": "balanced_subsample",
            "max_features": 200,
            "n_jobs": settings.n_jobs,
        }
        if classifier_dict is not None:
            self.classifier_dict.update(classifier_dict)
        self.classifier_dict["n_jobs"] = 1
        self.enable_cuml = enable_cuml
    
    def _convert_sparse_to_int32(self, X):
        if sp.isspmatrix_csr(X):
            return sp.csr_matrix(
                (X.data, X.indices.astype(np.int32), X.indptr.astype(np.int32)),
                shape=X.shape
            )
        return X
    def _batched_predict(self, rf, X, batch_size=2_000_000):
        """
        rf.predict accepts only int32 sparse matrices
        this functuon splits X into batches and predicts them one by one
        """
        n = X.shape[0]
        preds = np.empty(n, dtype=np.int32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)

            X_batch = X[start:end]

            # Safety check 
            nnz = X_batch.indptr[-1]
            if nnz >= 2_147_483_647:
                raise RuntimeError(
                    f"Batch has too many non-zero elements: {nnz} >= 2^31-1"
                )
            
           
            if X_batch.shape[1] >= 2_147_483_647:
                raise RuntimeError(
                    f"Batch has too many columns: {X_batch.shape[1]} >= 2^31-1"
                )
            
            # Optional Check 3: Verify max column index if you want to be extra safe
            if len(X_batch.indices) > 0 and X_batch.indices.max() >= 2_147_483_647:
                raise RuntimeError(
                    f"Maximum column index too large: {X_batch.indices.max()} >= 2^31-1"
                )
            X_batch = self._convert_sparse_to_int32(X_batch)
            preds[start:end] = rf.predict(X_batch)

            logging.info(f"RF predicted {end:,}/{n:,} cells")

        return preds
    
    def _batched_predict_max_proba(self, rf, X, batch_size=2_000_000):
        n = X.shape[0]
        max_proba = np.empty(n, dtype=np.float32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)

            X_batch = X[start:end]

            # Safety check 
            nnz = X_batch.indptr[-1]
            if nnz >= 2_147_483_647:
                raise RuntimeError(
                    f"Batch has too many non-zero elements: {nnz} >= 2^31-1"
                )
            
           
            if X_batch.shape[1] >= 2_147_483_647:
                raise RuntimeError(
                    f"Batch has too many columns: {X_batch.shape[1]} >= 2^31-1"
                )
            
            # Optional Check 3: Verify max column index if you want to be extra safe
            if len(X_batch.indices) > 0 and X_batch.indices.max() >= 2_147_483_647:
                raise RuntimeError(
                    f"Maximum column index too large: {X_batch.indices.max()} >= 2^31-1"
                )

            X_batch = self._convert_sparse_to_int32(X_batch)
            proba = rf.predict_proba(X_batch)
            max_proba[start:end] = np.max(proba, axis=1).astype(np.float32)

            logging.info(f"RF predicted probability {end:,}/{n:,} cells")

        return max_proba

        
    def predict(self, adata):
        """
        Predict celltypes using Random Forest.
        Parameters
        ----------
        adata
            AnnData object. Results are stored in adata.obs[self.result_key].
        """
        logging.info(f'Computing random forest classifier. Storing prediction in adata.obs["{self.result_key}"]')
        
        mask = adata.obs["_predict_cells"] == "relabel"
        
        # Build training set if retraining
        if adata.uns["_prediction_mode"] == "retrain":
            train_idx = adata.obs["_ref_subsample"]
            train_x = adata[train_idx].layers[self.layer_key] if self.layer_key else adata[train_idx].X
            
            # Convert sparse matrix indices to int32 if needed
            train_x = self._convert_sparse_to_int32(train_x)
            
            labels = adata.obs[self.labels_key]
            if not pd.api.types.is_categorical_dtype(labels):
                labels = labels.astype("category")
            train_y = labels.loc[train_idx].cat.codes.to_numpy()
            
            # Ensure max_features is valid
            n_features = train_x.shape[1]
            mf = self.classifier_dict.get("max_features", 200)
            if isinstance(mf, int) and mf > n_features:
                self.classifier_dict["max_features"] = min(mf, n_features)
            
            rf = RandomForestClassifier(**self.classifier_dict)
            rf.fit(train_x, train_y)
            
            model_path = os.path.join(adata.uns["_save_path_trained_models"], "rf_classifier.joblib")
            joblib.dump(rf, model_path)
        else:
            model_path = os.path.join(adata.uns["_save_path_trained_models"], "rf_classifier.joblib")
            rf = joblib.load(model_path)
        
        # Build test set strictly from mask
        if self.layer_key:
            test_x = adata[mask].layers[self.layer_key]
        else:
            test_x = adata[mask].X
        
        # Convert sparse matrix indices to int32 if needed
        pred_codes = self._batched_predict(
            rf,
            test_x,
            batch_size=1_000_000,  # conservative and safe
        )
        label_categories = np.asarray(adata.uns["label_categories"])
        pred_labels = label_categories[pred_codes]
        
        # Initialize result column if missing
        if self.result_key not in adata.obs.columns:
            adata.obs[self.result_key] = adata.uns["unknown_celltype_label"]
        
        adata.obs.loc[mask, self.result_key] = pred_labels
        
        # Probabilities (if requested)
        if self.return_probabilities:
            prob_col = f"{self.result_key}_probabilities"
            if prob_col not in adata.obs.columns:
                adata.obs[prob_col] = np.nan
            adata.obs.loc[mask, prob_col] = self._batched_predict_max_proba(
                rf,
                test_x,
                batch_size=1_000_000,
            )