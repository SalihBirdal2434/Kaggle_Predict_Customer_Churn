import pandas as pd
import numpy as np
import time
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score # Yeni metrikler eklendi
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

class ModelBuilding:
    """
    Uçtan uca müşteri kaybı tahminleme (Churn) boru hattı.
    K-Fold Cross Validation ile Test Averaging yaparak submission dosyaları üretir.
    """

    def __init__(self, train_df: pd.DataFrame, test_df: pd.DataFrame, test_ids: pd.Series, target_col: str = "Churn", n_splits: int = 5):
        self.X_train = train_df.drop(columns=[target_col], errors='ignore')
        self.y_train = train_df[target_col]
        self.X_test = test_df
        self.test_ids = test_ids
        self.target_col = target_col
        self.n_splits = n_splits

        # Storage
        self.models: dict[str, object] = {}
        self.oof_auc_scores: dict[str, float] = {}
        self.oof_predictions: dict[str, np.ndarray] = {} # Karar matrisi (Accuracy vb.) hesaplamak için OOF tahminlerini saklıyoruz
        self.test_predictions: dict[str, np.ndarray] = {}
        self.best_model_name: str | None = None

    def _get_models(self) -> dict[str, object]:
        return {
            "XGBoost": XGBClassifier(
                objective='binary:logistic',     
                eval_metric='auc',               
                scale_pos_weight=4.0,            
                n_estimators=4000,               
                learning_rate=0.01,              
                max_depth=5,                     
                min_child_weight=3,              
                subsample=0.8,                   
                colsample_bytree=0.8,            
                reg_lambda=3.0,                  
                tree_method='hist',              
                early_stopping_rounds=100,       
                random_state=42,                 
                n_jobs=-1,                       
                verbosity=0,
                enable_categorical=True                      
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=1500,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),
            "CatBoost": CatBoostClassifier(
                loss_function='Logloss',
                eval_metric='AUC',
                auto_class_weights='Balanced',
                iterations=1500,
                learning_rate=0.05,
                depth=6,
                use_best_model=True,
                early_stopping_rounds=100,
                l2_leaf_reg=3.0,
                random_strength=1.0,
                random_seed=42,
                verbose=False
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=500,
                max_depth=10, 
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        }

    def train_models(self, selected_models: list[str] = None):
        all_available_models = self._get_models()
        
        if selected_models:
            name_map = {name.lower(): name for name in all_available_models.keys()}
            models = {name_map[m.lower()]: all_available_models[name_map[m.lower()]] for m in selected_models if m.lower() in name_map}
        else:
            models = all_available_models

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)

        for name, model in models.items():
            print(f"\n🚀 --- Eğitiliyor: {name} ---")
            start = time.time()
            
            oof_preds = np.zeros(len(self.X_train))
            test_preds = np.zeros(len(self.X_test))

            for fold, (train_idx, val_idx) in enumerate(skf.split(self.X_train, self.y_train)):
                X_tr, y_tr = self.X_train.iloc[train_idx], self.y_train.iloc[train_idx]
                X_va, y_va = self.X_train.iloc[val_idx], self.y_train.iloc[val_idx]

                if name == "RandomForest":
                    model.fit(X_tr, y_tr)
                elif name == "LightGBM":
                    from lightgbm import early_stopping, log_evaluation
                    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
                else: 
                    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

                # Validasyon ve Test Olasılık (Probability) tahminleri
                oof_preds[val_idx] = model.predict_proba(X_va)[:, 1]
                test_preds += model.predict_proba(self.X_test)[:, 1] / self.n_splits

            oof_auc = roc_auc_score(self.y_train, oof_preds)
            print(f"✅ Gerçek (OOF) ROC-AUC: {oof_auc:.4f} | Süre: {time.time() - start:.1f}s")

            self.models[name] = model
            self.oof_auc_scores[name] = oof_auc
            self.oof_predictions[name] = oof_preds # Diğer metrikler için saklıyoruz
            self.test_predictions[name] = test_preds

    def evaluate_all_models(self):
        """Tüm modeller için kapsamlı sınıflandırma metriklerini (Accuracy, Precision vb.) yazdırır."""
        print("\n📊 MODEL KARŞILAŞTIRMA ÖZETİ (OOF Metrikleri)")
        print(f"{'Model':<15} | {'AUC':<7} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<7} | {'F1-Score':<8}")
        print("-" * 70)
        
        for name, auc in sorted(self.oof_auc_scores.items(), key=lambda x: x[1], reverse=True):
            # Olasılıkları 0 veya 1'e çevirmek için 0.5 threshold kullanıyoruz
            oof_preds_class = (self.oof_predictions[name] > 0.5).astype(int)
            
            acc = accuracy_score(self.y_train, oof_preds_class)
            prec = precision_score(self.y_train, oof_preds_class, zero_division=0)
            rec = recall_score(self.y_train, oof_preds_class, zero_division=0)
            f1 = f1_score(self.y_train, oof_preds_class, zero_division=0)
            
            print(f"{name:<15} | {auc:.4f}  | {acc:.4f}   | {prec:.4f}    | {rec:.4f}  | {f1:.4f}")

    def create_all_submissions(self, folder: str = "submissions"):
        if not os.path.exists(folder):
            os.makedirs(folder)
            
        print(f"\n📂 '{folder}/' klasörüne dosyalar çıkarılıyor...")
        
        best_auc = -1
        for name, preds in self.test_predictions.items():
            filename = f"{folder}/submission_{name}.csv"
            
            pd.DataFrame({
                "id": self.test_ids,
                self.target_col: preds 
            }).to_csv(filename, index=False)
            
            print(f" 📄 {filename} oluşturuldu. (Model AUC: {self.oof_auc_scores[name]:.4f})")
            
            if self.oof_auc_scores[name] > best_auc:
                best_auc = self.oof_auc_scores[name]
                self.best_model_name = name

    def run_pipeline(self, selected_models: list[str] = None):
        self.train_models(selected_models=selected_models)
        self.evaluate_all_models() 
        self.create_all_submissions()
        if self.best_model_name:
            print(f"\n🏆 En iyi model: {self.best_model_name} (AUC: {self.oof_auc_scores[self.best_model_name]:.4f})")