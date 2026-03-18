import pandas as pd

def load_data():

    # Load generation data
    generation = pd.read_csv("data/Plant_1_Generation_Data.csv")

    # Load weather sensor data
    weather = pd.read_csv("data/Plant_1_Weather_Sensor_Data.csv")

    # Convert DATE_TIME to datetime format
    generation["DATE_TIME"] = pd.to_datetime(generation["DATE_TIME"])
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"])

    # Merge datasets on DATE_TIME
    data = pd.merge(generation, weather, on="DATE_TIME")

    # Create time features
    data["hour"] = data["DATE_TIME"].dt.hour
    data["day"] = data["DATE_TIME"].dt.day

    return data


# Run this file directly to test
if __name__ == "__main__":
    data = load_data()

    print("Data loaded successfully\n")
    print(data.head())