from sklearn.ensemble import RandomForestClassifier

def create_model(params):

    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        criterion=params["criterion"],
        min_samples_split=params["min_samples_split"],
        random_state=42
    )

    return model