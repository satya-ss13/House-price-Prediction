import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression

hpp=pd.read_csv("/Users/haritejapallisetti/Downloads/gajuwaka_house_prices_synthetic.csv")
y=hpp["price_inr_lakh"]
categorical_columns = [
    "property_type",
    "furnishing",
    "facing",
    "lift",
    "gated_community",
    "swimming_pool",
    "gym"
]
X = hpp.drop(columns=["property_id", "locality", "price_inr_lakh"])

y= hpp["price_inr_lakh"]

for column in categorical_columns:
    print("\n", column)
    print(hpp[column].value_counts())
    categorical_columns = X.select_dtypes(include=["object"]).columns



X_encoded = pd.get_dummies(
    X,
    columns=["property_type", "furnishing", "facing"],
    dtype=int
)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)
model=LinearRegression()
model.fit(X_train,y_train)
print("Coeff:",model.coef_)
print("Intercept:",model.intercept_)
y_pred=model.predict(X_test)
y_pred = model.predict(X_test)

print("Predicted prices:")
print(y_pred[:10])

print("Actual prices:")
print(y_test[:10].values)

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10))

new_house = pd.DataFrame([{
    "property_type": "Apartment",
    "bhk": 2,
    "area_sqft": 950,
    "bathrooms": 2,
    "balconies": 1,
    "floor": 2,
    "total_floors": 5,
    "age_years": 5,
    "furnishing": "Semi-Furnished",
    "facing": "East",
    "parking_spaces": 1,
    "lift": 1,
    "gated_community": 1,
    "swimming_pool": 0,
    "gym": 1,
    "dist_bus_stand_km": 2,
    "dist_school_km": 1,
    "dist_hospital_km": 2
}])

new_house_encoded = pd.get_dummies(
    new_house,
    columns=["property_type", "furnishing", "facing"],
    dtype=int
)

new_house_encoded = new_house_encoded.reindex(
    columns=X_encoded.columns,
    fill_value=0
)

prediction = model.predict(new_house_encoded)

print("Predicted House Price:", round(prediction[0], 2), "Lakhs")