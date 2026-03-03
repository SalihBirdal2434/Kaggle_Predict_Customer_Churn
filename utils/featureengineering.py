import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

class FeatureEngineering:
    """
    Kaggle / Yarışma Standartlarında Özellik Mühendisliği Sınıfı.
    Veri sızıntısını önler ve SMOTE/Modeller için doğru kodlamayı yapar.
    """

    def __init__(self, train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str = "Churn"):
        self.train = train_df.copy()
        self.test = test_df.copy()
        self.target_col = target_col
        
        # ID sütunları modele girmemeli ama test setinde tahminleri gönderirken (submission) lazım olacak.
        # Bunları güvenli bir yere ayırıyoruz.
        self.train_ids = self.train.pop('id') if 'id' in self.train.columns else None
        self.test_ids = self.test.pop('id') if 'id' in self.test.columns else None

    def add_charge_difference(self):
        """
        Kaggle Grandmaster Taktiği: Sentetik veri üreticisinin (artifact) yaptığı 
        matematiksel hatayı yakalayarak ağaç modelleri için güçlü bir sinyal oluşturur.
        Formül: Charge_Difference = TotalCharges - (MonthlyCharges * tenure)
        """
        print("Altın Özellik Ekleniyor: 'Charge_Difference' (Harcama Sapması)...")
        
        gerekli_sutunlar = ['TotalCharges', 'MonthlyCharges', 'tenure']
        
        # Train seti için kontrol ve uygulama
        if all(col in self.train.columns for col in gerekli_sutunlar):
            self.train['Charge_Difference'] = self.train['TotalCharges'] - (self.train['MonthlyCharges'] * self.train['tenure'])
            
        # Test seti için kontrol ve uygulama
        if all(col in self.test.columns for col in gerekli_sutunlar):
            self.test['Charge_Difference'] = self.test['TotalCharges'] - (self.test['MonthlyCharges'] * self.test['tenure'])
            
        return self

    def log1p(self, columns: list[str] = ["MonthlyCharges", "TotalCharges"]):
        """Sağa çarpık sayısal sütunların logaritmasını alarak normalleştirir."""
        print(f"Log1p dönüşümü uygulanıyor: {columns}")
        for col in columns:
            if col in self.train.columns:
                self.train[col] = np.log1p(self.train[col])
            if col in self.test.columns:
                self.test[col] = np.log1p(self.test[col])
        return self

    def binning(self, column: str = "tenure", bins: int = 5):
        """
        Sayısal veriyi kutulara (bin) ayırır. 
        DİKKAT: Veri sızıntısını önlemek için sınırlar SADECE train setinden öğrenilir!
        """
        print(f"'{column}' sütunu {bins} parçaya bölünüyor (Leakage Korumalı).")
        if column in self.train.columns:
            # 1. Sınırları (bin_edges) sadece train'den hesapla
            _, bin_edges = pd.cut(self.train[column], bins=bins, retbins=True)
            
            # 2. Test setinde sınırların dışında kalan uç değerler NaN olmasın diye sınırları sonsuza esnet
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            
            # 3. Aynı sınırları hem train hem test setine uygula
            self.train[f"{column}_bin"] = pd.cut(self.train[column], bins=bin_edges, labels=False)
            self.test[f"{column}_bin"] = pd.cut(self.test[column], bins=bin_edges, labels=False)
            
            self.train.drop(columns=[column], inplace=True)
            self.test.drop(columns=[column], inplace=True)
        return self


    def apply_smote(self):
        """
        Sınıf dengesizliği için sadece train setine SMOTE uygular.
        Not: XGBoost/CatBoost kullanıyorsan bunu çağırmana gerek yok!
        """
        print("SMOTE ile sentetik veri üretiliyor...")
        
        # Hedef değişken (Churn: Yes/No) hala string ise sayısala (1/0) çevir
        if not pd.api.types.is_integer_dtype(self.train[self.target_col]):
            le_target = LabelEncoder()
            self.train[self.target_col] = le_target.fit_transform(self.train[self.target_col].astype(str))

        X = self.train.drop(columns=[self.target_col])
        y = self.train[self.target_col]
        
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        
        self.train = pd.DataFrame(X_res, columns=X.columns)
        self.train[self.target_col] = y_res
        
        print(f"SMOTE tamamlandı. Yeni Train boyutu: {self.train.shape}")
        return self

    def get_processed_data(self):
        """İşlenmiş eğitim ve test setlerini (ve test ID'lerini) döndürür."""
        return self.train, self.test, self.test_ids
    # Sınıfının (FeatureEngineering) içine eklenecek / güncellenecek kısımlar:

    def scale_numerical_features(self, columns: list[str] = ["MonthlyCharges", "TotalCharges"]):
        """
        Sayısal verileri standartlaştırır.
        ALTIN KURAL: Train için fit_transform(), Test için sadece transform() kullanılır!
        """
        print(f"Sayısal sütunlar ölçeklendiriliyor (StandardScaler): {columns}")
        
        scaler = StandardScaler()
        
        # 1. TRAIN SETİ: Hem verinin ortalama/varyansını öğren (fit) hem de dönüştür (transform)
        self.train[columns] = scaler.fit_transform(self.train[columns])
        
        # 2. TEST SETİ: SADECE dönüştür (transform). Asla fit yapma! Train'den öğrenilen ölçüleri kullan.
        self.test[columns] = scaler.transform(self.test[columns])
        
        return self

    def encode_features(self):
        """
        Kategorik değişkenleri Scikit-Learn OneHotEncoder ile dönüştürür.
        Bu yöntem pd.get_dummies'e göre daha profesyoneldir ve train/test sızıntısını kesin önler.
        """
        print("Kategorik özelliklere Scikit-Learn ile One-Hot Encoding uygulanıyor...")
        
        # Hedef değişken (Churn) işlemleri (Sadece Train'de var)
        y_train = self.train.pop(self.target_col)
        if not pd.api.types.is_numeric_dtype(y_train):
            le_target = LabelEncoder()
            y_train = le_target.fit_transform(y_train.astype(str))
            
        # Sadece kategorik (object/category) sütunları bul
        cat_cols = self.train.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if len(cat_cols) > 0:
            # OneHotEncoder'ı tanımla (handle_unknown='ignore' test setinde yeni bir kategori çıkarsa hata vermesini önler)
            ohe = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
            
            # 1. TRAIN SETİ: Kategorileri öğren ve dönüştür (fit_transform)
            train_encoded_array = ohe.fit_transform(self.train[cat_cols])
            
            # 2. TEST SETİ: Sadece dönüştür (transform)
            test_encoded_array = ohe.transform(self.test[cat_cols])
            
            # Numpy dizilerini tekrar Pandas DataFrame'e çevir ve sütun isimlerini al
            encoded_col_names = ohe.get_feature_names_out(cat_cols)
            
            train_encoded_df = pd.DataFrame(train_encoded_array, columns=encoded_col_names, index=self.train.index)
            test_encoded_df = pd.DataFrame(test_encoded_array, columns=encoded_col_names, index=self.test.index)
            
            # Eski kategorik sütunları sil ve yeni One-Hot sütunlarını ekle
            self.train = pd.concat([self.train.drop(columns=cat_cols), train_encoded_df], axis=1)
            self.test = pd.concat([self.test.drop(columns=cat_cols), test_encoded_df], axis=1)
            
        # Hedef değişkeni yerine koy
        self.train[self.target_col] = y_train
        
        return self
