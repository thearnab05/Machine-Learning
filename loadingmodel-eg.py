from sklearn.linear_model import LinearRegression

x_train = [[1], [2], [3], [4], [5]]
y_train = [35, 45, 55, 65, 75]
model = LinearRegression()
model.fit(x_train, y_train)
x_test = [[6], [7]]
y_test = [85, 95]

print(model.predict(x_test))
print(model.score(x_test, y_test))