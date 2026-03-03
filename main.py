import time
from utils.data_preprocessing import DefineData # Senin kendi modülün varsayıyorum
from utils.featureengineering import FeatureEngineering
from utils.model_building import ModelBuilding

def main():
    # --- MODEL SELECTION ---
    # Seçenekler: ["XGBoost", "LightGBM", "CatBoost", "RandomForest"]
    # Hepsini eğitmek istersen None yapabilirsin
    models_to_train = ["XGBoost"] 

    print("--- 1. LOADING DATA ---")
    data_loader = DefineData("data/train.csv", "data/test.csv")
    train_raw = data_loader.train
    test_raw = data_loader.test

    print("\n--- 2. FEATURE ENGINEERING ---")
    fe = FeatureEngineering(train_raw, test_raw)
    fe.add_charge_difference()
    fe.log1p(columns=["MonthlyCharges", "TotalCharges"])
    fe.binning(column="tenure", bins=5)
    fe.scale_numerical_features(["MonthlyCharges", "TotalCharges", "Charge_Difference"])
    
    # KRİTİK EKSİK: Modellerin ve SMOTE'un çalışması için kategorik veriler sayısala dönmeli!
    fe.encode_features() 
    
    # DİKKAT: XGBoost/LightGBM'de class_weight veya scale_pos_weight kullandığımız için SMOTE'a gerek YOK.
    # İkisini aynı anda kullanmak modelin dengesini bozar. O yüzden yoruma aldık.
    # fe.apply_smote() 
    
    # 3 Değişkeni doğru şekilde karşılıyoruz
    train_final, test_final, test_ids = fe.get_processed_data()

    print("\n--- 3. MODEL BUILDING & INDIVIDUAL SUBMISSIONS ---")
    start_time = time.time()
    
    model_pipeline = ModelBuilding(
        train_df=train_final, 
        test_df=test_final, 
        test_ids=test_ids,
        n_splits=10 # Hızlı test için 5'e çektim, yarışma tesliminde 10 yapabilirsin
    )
    
    # Pipeline'ı çalıştır
    model_pipeline.run_pipeline(selected_models=models_to_train)

    elapsed = time.time() - start_time
    print(f"\n⏱  Toplam Modelleme Süresi: {elapsed:.1f}s ({elapsed/60:.1f} dk)")
    print("✅ Seçilen modeller için submission dosyaları 'submissions/' klasörüne kaydedildi.")

if __name__ == "__main__":
    main()