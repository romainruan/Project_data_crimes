import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def famille(desc):
    d = str(desc).upper()
    if any(m in d for m in ["HOMICIDE", "MANSLAUGHTER", "RAPE", "KIDNAP", "ROBBERY", "ASSAULT WITH DEADLY"]):
        return "Violent grave"
    if any(m in d for m in ["ASSAULT", "BATTERY", "THREAT", "INTIMATE PARTNER", "CHILD ABUSE", "STALKING"]):
        return "Violent modere"
    if any(m in d for m in ["BURGLARY", "VEHICLE - STOLEN", "THEFT", "STOLEN", "SHOPLIFTING", "PURSE SNATCHING", "PICKPOCKET"]):
        return "Vol"
    if any(m in d for m in ["VANDALISM", "ARSON", "TRESPASS", "GRAFFITI"]):
        return "Degradation"
    return "Autre"

def preparer(df):
    """Nettoyage commun aux deux méthodes."""
    cols = ["Crm Cd Desc", "Vict Age", "Vict Sex", "AREA NAME", "DATE OCC", "TIME OCC"]
    data = df[cols].dropna()
    data = data[(data["Vict Age"] > 0) & (data["Vict Age"] < 100)]
    data = data[data["Vict Sex"].isin(["M", "F"])].copy()
    data["famille"] = data["Crm Cd Desc"].apply(famille)
    return data

def scores_classes(y_test, pred):
    return {
        "Balanced accuracy": balanced_accuracy_score(y_test, pred),
        "F1 macro": f1_score(y_test, pred, average="macro"),
    }

# ---------- ANCIENNES MÉTHODES ----------

def methode_ancienne(data):
    """5 familles, variables : âge, sexe, quartier."""
    X = pd.get_dummies(data[["Vict Age", "Vict Sex", "AREA NAME"]], drop_first=True)
    y_num, _ = pd.factorize(data["famille"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42, stratify=y_num
    )

    base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    logit = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, y_train)
    poids = compute_sample_weight("balanced", y_train)
    xgb = XGBClassifier(tree_method="hist", n_estimators=200, max_depth=6, n_jobs=-1)
    xgb.fit(X_train, y_train, sample_weight=poids)

    return {
        "Baseline": scores_classes(y_test, base.predict(X_test)),
        "Logistique": scores_classes(y_test, logit.predict(X_test)),
        "XGBoost": scores_classes(y_test, xgb.predict(X_test)),
    }

# ---------- MÉTHODES AMÉLIORÉES ----------

def methode_amelioree(data):
    """Cible binaire violent/non violent, + heure, mois, jour."""
    data = data.copy()
    data["heure"] = data["TIME OCC"] // 100
    dates = pd.to_datetime(data["DATE OCC"], format="mixed")
    data["mois"] = dates.dt.month
    data["jour_semaine"] = dates.dt.dayofweek
    data["violent"] = data["famille"].isin(["Violent grave", "Violent modere"]).astype(int)

    X = pd.get_dummies(
        data[["Vict Age", "Vict Sex", "AREA NAME", "heure", "mois", "jour_semaine"]],
        drop_first=True,
    )
    y = data["violent"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    logit = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ).fit(X_train, y_train)
    poids = compute_sample_weight("balanced", y_train)
    xgb = XGBClassifier(tree_method="hist", n_estimators=200, max_depth=6, n_jobs=-1)
    xgb.fit(X_train, y_train, sample_weight=poids)

    resultats = {"Baseline": scores_classes(y_test, base.predict(X_test))}
    for nom, modele in [("Logistique", logit), ("XGBoost", xgb)]:
        proba = modele.predict_proba(X_test)[:, 1]
        res = scores_classes(y_test, (proba >= 0.5).astype(int))
        res["AUC"] = roc_auc_score(y_test, proba)
        resultats[nom] = res
    return resultats
# ---------- COMPARAISON ----------

def afficher(resultats):
    for modele, scores in resultats.items():
        txt = " | ".join(f"{k} : {v:.3f}" for k, v in scores.items())
        print(f"{modele:<11} {txt}")

def comparer(df):
    data = preparer(df)
    print(data["famille"].value_counts(), "\n")
    print("=== ANCIENNE MÉTHODE (5 classes) ===")
    afficher(methode_ancienne(data))
    print("\n=== MÉTHODE AMÉLIORÉE (violent / non violent) ===")
    afficher(methode_amelioree(data))

df = pd.read_csv("Crime_Data_from_2020_to_Present.csv")
comparer(df)
