import pandas as pd
line = "-" * 50

df = pd.read_csv('https://raw.githubusercontent.com/jorisvandenbossche/pandas-tutorial/master/data/titanic.csv')

print(line)
print(df.describe(include="all"))
print(df.head(10).to_string())
print(line)

print(df.info())
print(line)

print(df.describe(include="all").to_string())
print(line)
print(df.columns)
print(line)
print(df.dtypes)
print(line)
print(df.isna().sum())
print(line)
print(df.nunique())
print(line)
# ==================================================
# составь таблицу с названием признака, типом, количеством пропусков и числом уникальных значений
# ==================================================

temp_dt = pd.DataFrame({
    "feature": ['PassengerId', 'Survived', 'Pclass','Name', 'Sex', 'Age',
                'SibSp','Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'],
    "dtype": ["int64","int64","int64","str","str","float64",
              "int64","int64","str","float64","str","str"],
    "missing": [0,0,0,0,0,177,0,0,0,0,687,2],
    "unique": [891,2,3,891,2,88,7,7,681,248,147,3]
})

print(temp_dt)
print(line)

# ==================================================
# очисти данные и обоснуй каждое изменение
# ==================================================


df["Cabin"] = df["Cabin"].fillna("Without Cabin")
#Добавил подпись без каюты, у кого не было ,чтобы потом определить их на палобу


# ==================================================
##Вопрос 1
# Сколько пассажиров старше 50 лет.
# Какие их имена, возраст и класс билета.
# ==================================================
pass_50 = df[df["Age"] > 50]
count_50 = len(pass_50)
print(count_50)
print(line)
temp_data = pass_50[["Name","Age","Pclass"]]
print(temp_data)
print(line)


# ==================================================
# Вопрос 2
# Найди всех женщин, которые выжили и путешествовали первым классом.
# Выведи их количество.
# ==================================================
woman_is_live = df[(df["Sex"] == "female") & (df["Survived"]==1) &(df["Pclass"]==1) ]
print(woman_is_live)
print(line)
print(len(woman_is_live))
print(line)

# ==================================================
# Вопрос 3
#Найди пассажиров первого или второго класса, которым было меньше 18 лет
# Выведи их имена, возраст и класс билета.
# ==================================================
passenger =df[(df["Age"]<18)&((df["Pclass"] == 1) |(df["Pclass"] == 2)) ]
print(passenger[["Name","Age","Pclass"]])
print(line)


# ==================================================
# 4. Фильтрация и сортировка
# Найди пять пассажиров, которые выжили и заплатили больше всего за билет.
# Выведи их имена, стоимость билета и класс.
# ==================================================
survived_people = df[df["Survived"]==1]
rich_people = survived_people.sort_values(by="Fare",ascending=False)
print(rich_people[["Name","Fare","Pclass"]])
print(line)



# ==================================================
# 5. Фильтрация с вычисляемым условием
# Найди пассажиров, которые одновременно:
# - заплатили за билет больше средней стоимости билета по всему датасету;
# - путешествовали без родственников (SibSp = 0 и Parch = 0);
# - имеют известный возраст.
# Выведи их имена, возраст, стоимость билета и общее количество таких пассажиров.
# ==================================================
mean_fare = df["Fare"].mean()
passenger_correct = df[(df["SibSp"]==0) &(df["Parch"]==0) & (df["Age"].notna()) & (df["Fare"]>mean_fare )]
print(passenger_correct[["Name","Fare","Fare"]])
print(f"Количество пассажиров : {len(passenger_correct)}")
print(line)

df["Deck"] = df["Cabin"]
df.loc[(df["Deck"] == "Without Cabin","Deck") ] = "On Deck"
df.loc[(df["Deck"] != "On Deck","Deck") ] = "In Cabin"


df["Surname"] = df["Name"].str.split(",").str[0]
count_same_surname = df.groupby("Surname")["Name"].transform("size")

print(line)

df["Alone"] = (count_same_surname >= 2).map({
    True: "With Family",
    False: "Alone"
})


df["Milf"] = ((df["Sex"] == "female") & (df["Age"] >= 30) & (df["Parch"] >= 1)).map({
    True: "Milf",
    False: "Not Milf"
})
print(df.head(10).to_string())

avg_survived = pd.pivot_table(
    df,
    index="Sex",
    columns="Pclass",
    values=("Survived"),
    aggfunc="mean",
    fill_value=0,
    margins=True,
    margins_name="totals"
) *100
print(avg_survived.round(2))

print(line)
df.to_csv("dataset.csv", index=False)