import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import r2_score

def load_and_clean_data(filename):


    df = pd.read_csv(filename)

    laptop_df = pd.read_csv("laptop_data.csv")
    df["Laptop screen time"] = laptop_df["screen time"]

    df = df.set_index("Date")    
    df_with_data = df.dropna()
    df_no_data = df.loc["2/10/26":"3/07/26"]

    x = df_with_data[["Laptop screen time"]]
    y = df_with_data[["screen time"]]
    return df, df_with_data, df_no_data

def make_scatter_plot(x,y):
    plt.scatter(x,y, c = "orange")
    plt.xlabel("Laptop screen time")
    plt.ylabel("Phone Screen time")
    plt.title("Phone vs Laptop Screen Time (Minutes)")


    X_train, X_test, y_train, y_test = train_test_split(x,y, test_size=.20, random_state=0)

    lin_reg = LinearRegression()
    lin_reg.fit(x, y)
    m = lin_reg.coef_[0]
    b = lin_reg.intercept_
    # print("m:", m, "b:", b)

    x_train = X_train.iloc[:,0] # back to 1D for plotting


    plt.plot([x_train.min(), x_train.max()], [m *x_train.min() + b, m*x_train.max() + b], lw=4, c="red")

    plt.show()
    return lin_reg

def make_bar(x,y,x_label,y_label,title):

    plt.bar(x,y)
    plt.xlabel(x_label)
    plt.xticks(ticks=x[::7],size=10,rotation=45)
    plt.ylabel(y_label)
    plt.title(title)
    plt.show


    

def fill_data(df_no_data, lin_reg, df):
    y = df_no_data["Laptop screen time"].values.reshape(-1,1)

    c = df["screen time"].mean()
    y_pred = lin_reg.predict(y)
        # print(y_pred)
    y_pred = y_pred.reshape(1,-1)


    df["screen time"] = df["screen time"].fillna(value=(df["screen time"].mean()))

    df.loc[df["screen time"] == c,"screen time"] = df.loc[df["screen time"] == c,"screen time"] + 2*(y_pred[0] - c)/3
    for i in df[["unlocks", "notifications recieved", "Laptop screen time"]]:
        df[i] = df[i].fillna(value=df[i].mean())

    y = df["screen time"]
    x = df.index

    plt.bar(x,y)
    plt.xlabel("Date")

    plt.xticks(ticks=x[::7],size=10,rotation=45)

    plt.title("Phone Screen Time with Predicted Screen Time")
    plt.show

def make_pie(feature):
    p = pd.read_csv("phone_data.csv")[feature]
    p = p.dropna()
    values = []
    for i in p.unique():
        values += [p.value_counts()[i]]

    plt.title(feature)
    plt.pie(values, labels = p.unique())
    plt.show

def compare_knn_to_tree_clf(X,y):

    scaler = MinMaxScaler()

    x_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(x_scaled,y, test_size=.25, random_state=0)


    knn_clf = KNeighborsClassifier(n_neighbors=5)
    knn_clf.fit(X_train, y_train)
    y_predicted_knn = knn_clf.predict(X_test)

    a_s = accuracy_score(y_test, y_predicted_knn)
    print(f"KNN accuracy: {a_s}")

    
    tree_clf = DecisionTreeClassifier(max_depth=3, random_state=0)
    tree_clf.fit(X_train,y_train)
    tree_clf_y_predicted = tree_clf.predict(X_test)
    print(f"Tree Classifier Accuracy: {accuracy_score(y_test, tree_clf_y_predicted)}")
    plt.figure(layout="constrained", dpi=300)
    plot_tree(tree_clf, feature_names=X.columns, filled=True)
    plt.show()

def regression_model(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=.25, random_state=0)

    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    m = lin_reg.coef_[1]
    b = lin_reg.intercept_
    # print("m:", m, "b:", b)

    x_train = X_train.iloc[:,1] # back to 1D for plotting
    plt.scatter(x_train, y_train)

    plt.plot([x_train.min(), x_train.max()], [m *x_train.min() + b, m*x_train.max() + b], lw=4, c="red")

    plt.show()

    y_pred = lin_reg.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print("R2:", r2)