#imports
import pandas as pd
import numpy as np
from pathlib import Path
from cassandra.cluster import Cluster
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import mlflow
import mlflow.sklearn



def train_flight_model():
    #cassandra connection
    print("Connecting to Cassandra to fetch training data")
    cluster = Cluster(['127.0.0.1'], port=9042)
    session = cluster.connect('flight_db')

    #loading data into pandas
    #grabbing the key numerical features
    query = "SELECT depdelay, arrdelay, distance FROM flights"
    rows = session.execute(query)
    df = pd.DataFrame(list(rows))


#error handling
    if df.empty:
        print("error: no data found in Cassandra")
        return


    # if there are missing values, drop them
    df = df.dropna()
    print(f"Total records for training: {len(df)}")

    #Defining the features and the target
    #So, we are predicting "arrdelay" based on "depdelay" and "distance"
    X = df[['depdelay', 'distance']]
    y = df['arrdelay']

    # Train test split, 80/20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_experiment("Flight_Delay_Regression")

    with mlflow.start_run():
        print("Training Linear Regression model")
        model = LinearRegression()
        model.fit(X_train, y_train)


        #predictions on the test set
        predictions = model.predict(X_test)

        #metrics calculation
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)


        #Printing Results and Logging to MLflow
        print("Model Results")
        print(f"R2 Score:{r2:.2f}")
        print(f"RMSE (Avg Error in Minutes): {rmse:.2f}")
        print(f"MAE (Avg Error in Minutes): {mae:.2f}")

       #logging to mlflow
        mlflow.log_param("data_rows", len(df))
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)
        
        # save model
        mlflow.sklearn.log_model(model, "flight_delay_model")

        # save predictions for dashboard
        output_dir = Path("data")
        output_dir.mkdir(parents=True, exist_ok=True)

        predictions_df = pd.DataFrame({
            "actual_arrdelay": y_test.values,
            "predicted_arrdelay": predictions
        })
        predictions_df["residual"] = (
            predictions_df["actual_arrdelay"] - predictions_df["predicted_arrdelay"]
        )
        predictions_df.to_csv(output_dir / "predictions.csv", index=False)

        print("Saved dashboard data to data/predictions.csv")
        print("Experiment logged to MLflow UI (http://localhost:5000)")

    cluster.shutdown()


if __name__ == "__main__":
    train_flight_model()