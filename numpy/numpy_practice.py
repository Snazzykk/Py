
import numpy as np
import time

line = "-" * 50

# ==================================================
# 1. Создание массивов и свойства
# ==================================================

print("\n1. Создание массивов и свойства")
print(line)

# 1. Создание одномерных массивов
a = np.array([3])
b = np.arange(0, 5)
c = np.linspace(0, 5, 3)

# 2. Создание матриц
zero = np.full((2, 3), 0)
ones = np.full((2, 3), 1)

rng = np.random.default_rng(42)
random_array = rng.integers(0, 10, (2, 3))

# Свойства массивов
for arr in [a, b, c, zero, ones, random_array]:
    print(f"Array:\n{arr}")
    print(f"Shape = {arr.shape}")
    print(f"Ndim = {arr.ndim}")
    print(f"Size = {arr.size}")
    print(f"Dtype = {arr.dtype}")
    print(f"Nbytes = {arr.nbytes}")
    print(line)

# 3. Изменение типа данных и сравнение памяти
int_array = np.array([1, 2, 3], dtype=np.int64)
float_array = int_array.astype(np.float32)

print(f"Int array: {int_array}")
print(f"Memory: {int_array.nbytes} байт")

print(f"Float array: {float_array}")
print(f"Memory: {float_array.nbytes} байт")
print(line)

# 4. Единичная и диагональная матрицы
h = np.eye(3)
diag = np.diag(np.arange(1, 4))

print("Единичная матрица:\n", h)
print("Диагональная матрица:\n", diag)


# ==================================================
# 2. Индексация, срезы, copy и view
# ==================================================

print("\n2. Индексация, срезы, copy и view")
print(line)

w = np.arange(1, 37).reshape(6, 6)

print("Исходная матрица:\n", w)
print(line)

# 1. Индексация и срезы
print("Вторая строка:\n", w[1])
print("Последний столбец:\n", w[:, -1])
print("Центральный блок 2x2:\n", w[2:4, 2:4])
print(line)

# 2. Изменение порядка строк и столбцов
print("Обратный порядок строк:\n", w[::-1, :])
print("Обратный порядок столбцов:\n", w[:, ::-1])
print("Обратный порядок строк и столбцов:\n", w[::-1, ::-1])
print(line)

# 3. Boolean mask
w[w % 2 == 0] = 0

print("Замена чётных элементов на 0:\n", w)
print(line)

# 4. View через срез
new_array = w[1:3, :]
new_array[0, :] = 2

print("View:\n", new_array)
print("Исходный массив:\n", w)

print("Общая память:", np.shares_memory(w, new_array))
print(line)

# 5. Copy
copy_array = w[1:3, :].copy()
copy_array[0, :] = 3

print("Copy:\n", copy_array)
print("Исходный массив:\n", w)

print("Общая память:", np.shares_memory(w, copy_array))

# View использует общую память с исходным массивом.
# Copy создаёт независимую копию массива.
# Изменение Copy не влияет на исходный массив.


# ==================================================
# 3. Форма и объединение массивов
# ==================================================

print("\n3. Форма и объединение массивов")
print(line)

# 1. Изменение формы
arange_1 = np.arange(0, 24)
arange_2 = arange_1.reshape(4, 6)
arange_3 = arange_1.reshape(2, 3, 4)
arange_4 = arange_3.reshape(-1)

print("Исходный массив:\n", arange_1)
print("Shape 4x6:\n", arange_2)
print("Shape 2x3x4:\n", arange_3)
print("Обратно в одномерный массив:\n", arange_4)
print(line)

# 2. Сравнение reshape, ravel и flatten
reshape_array = arange_3.reshape(-1)
ravel_array = arange_3.ravel()
flatten_array = arange_3.flatten()

print("Reshape:", reshape_array)
print("Ravel:", ravel_array)
print("Flatten:", flatten_array)

print("Reshape shares memory:",
      np.shares_memory(arange_3, reshape_array))

print("Ravel shares memory:",
      np.shares_memory(arange_3, ravel_array))

print("Flatten shares memory:",
      np.shares_memory(arange_3, flatten_array))

# flatten() всегда создаёт копию.
# ravel() возвращает View, если возможно.
# reshape(-1) возвращает View, если возможно.

print(line)

# 3. Объединение массивов
array_a = np.array([
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1]
])

array_b = np.array([
    [6, 7, 8, 9, 10],
    [10, 9, 8, 7, 6]
])

array_c = np.concatenate((array_a, array_b), axis=0)
array_d = np.concatenate((array_a, array_b), axis=1)

print("Объединение по строкам:\n", array_c)
print("Объединение по столбцам:\n", array_d)
print(line)

# 4. Разделение матрицы
array_e, array_f = np.split(array_d, 2, axis=1)

print("Первая часть:\n", array_e)
print("Вторая часть:\n", array_f)
print(line)

# 5. Изменение порядка осей
a = np.arange(24).reshape(2, 3, 4)
b = a.transpose(1, 0, 2)

print("Shape до:", a.shape)
print("Shape после:", b.shape)
print("Массив после транспонирования:\n", b)

# NumPy может изменить форму без копирования,
# если новая форма совместима с расположением данных в памяти.
# В этом случае создаётся View.
# В противном случае NumPy создаёт копию.


# ==================================================
# 4. Векторизация, ufunc и broadcasting
# ==================================================

print("\n4. Векторизация, ufunc и broadcasting")
print(line)

# 1. Универсальные функции
v = np.array([1, 2, 3, 4])

print("Square:", np.square(v))
print("Sqrt:", np.sqrt(v))
print("Exp:", np.exp(v))
print("Log:", np.log(v))
print(line)

matrix = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10]
])

# 2. Нормализация каждой строки
sum_el = np.sum(matrix, axis=1, keepdims=True)
normal_matrix = np.divide(matrix, sum_el)

print("Нормализованная матрица:\n", normal_matrix)
print("Проверка суммы строк:", np.sum(normal_matrix, axis=1))
print(line)

# 3. Стандартизация каждого столбца
avg_el = np.mean(matrix, axis=0)
stndart = np.std(matrix, axis=0)

stdt_el = np.subtract(matrix, avg_el)
z = np.divide(stdt_el, stndart)

print("Среднее:", avg_el)
print("Стандартное отклонение:", stndart)
print("Стандартизированная матрица:\n", z)

print("Проверка Mean:", np.mean(z, axis=0))
print("Проверка Std:", np.std(z, axis=0))
print(line)

# 4. Broadcasting
v = np.array([10, 20, 30, 40, 50])

new_array = np.add(v, matrix)

print("Прибавление вектора к матрице:\n", new_array)
print(line)

# 5. Попарные евклидовы расстояния
a = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

b = np.array([
    [2, 3],
    [4, 5]
])

distance = np.sqrt(
    np.sum((a[:, None, :] - b[None, :, :])**2, axis=2)
)

print("Евклидовы расстояния:\n", distance)
print(line)

# 6. Сравнение скорости Python и NumPy
a = np.arange(1_000_000, dtype=np.float64)

# Python-цикл
start = time.perf_counter()

b = []

for x in a:
    b.append(x**2)

b = np.array(b)

python_time = time.perf_counter() - start

# Векторизация NumPy
start = time.perf_counter()

c = np.square(a)

numpy_time = time.perf_counter() - start

# Сравнение результатов
print(f"Python: {python_time:.6f} сек.")
print(f"NumPy: {numpy_time:.6f} сек.")
print(f"Ускорение: {python_time / numpy_time:.2f} раз")

print("Результаты совпадают:", np.allclose(b, c))


# ==================================================
# 5. Сортировка, поиск и фильтрация
# ==================================================

print("\n5. Сортировка, поиск и фильтрация")
print(line)

# 1. Сортировка по строкам и столбцам
array_sort1 = np.array([
    [4, 2, 1, 3],
    [6, 8, 7, 5]
])

sort1 = np.sort(array_sort1, axis=0)
sort2 = np.sort(array_sort1, axis=1)

print("Исходная матрица:\n", array_sort1)
print("Сортировка по столбцам:\n", sort1)
print("Сортировка по строкам:\n", sort2)
print(line)

# 2. Индексы минимальных и максимальных элементов
inx_min = np.argmin(array_sort1, axis=1)
inx_max = np.argmax(array_sort1, axis=1)

print("Min indexes:", inx_min)
print("Max indexes:", inx_max)
print(line)

# 3. Фильтрация значений от 25 до 75
wh = np.array([2, 20, 45, 25, 66, 75, 76, 80, 100])

filter_array = wh[(wh >= 25) & (wh <= 75)]

print("Исходный массив:", wh)
print("Отфильтрованный массив:", filter_array)
print(line)

# 4. Ограничение значений через clip
cl = np.clip(wh, 25, 75)

print("Clip:", cl)
print(line)

# 5. Уникальные значения и количество повторений
unique_array, counts = np.unique(wh, return_counts=True)

print("Уникальные значения:", unique_array)
print("Количество повторений:", counts)

# Уникальные значения после clip
unique_array_filter, counts_filter = np.unique(
    cl, return_counts=True
)

print("Уникальные значения после clip:", unique_array_filter)
print("Количество повторений:", counts_filter)
print(line)

# 6. Фильтрация строк по среднему значению
matrix_mean = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

mean = np.mean(matrix_mean)
mean_1 = np.mean(matrix_mean, axis=1)

mask = mean < mean_1
filtered = matrix_mean[mask]

print("Общее среднее:", mean)
print("Среднее каждой строки:", mean_1)
print("Boolean mask:", mask)
print("Отфильтрованные строки:\n", filtered)


# ==================================================
# 6. Агрегации и случайные данные
# ==================================================

print("\n6. Агрегации и случайные данные")
print(line)

# 1. Создание воспроизводимой выборки
rnd = np.random.default_rng(42)

array_rnd = rnd.integers(0, 50, size=(3, 4))

print("Случайная матрица:\n", array_rnd)

# Проверка воспроизводимости
rnd2 = np.random.default_rng(42)
array_rnd2 = rnd2.integers(0, 50, size=(3, 4))

print("Массивы совпадают:",
      np.array_equal(array_rnd, array_rnd2))
print(line)

# 2. Агрегации по всему массиву
sum_rnd = np.sum(array_rnd)
avg_rnd = np.mean(array_rnd)
med_rnd = np.median(array_rnd)
var_rnd = np.var(array_rnd)
std_rnd = np.std(array_rnd)
per_rnd = np.percentile(array_rnd, [25, 50, 75])

print("Агрегации по всему массиву")
print("Sum:", sum_rnd)
print("Mean:", avg_rnd)
print("Median:", med_rnd)
print("Variance:", var_rnd)
print("Std:", std_rnd)
print("Percentiles:", per_rnd)
print(line)

# 3. Агрегации по столбцам
sum_rnd1 = np.sum(array_rnd, axis=0)
avg_rnd1 = np.mean(array_rnd, axis=0)
med_rnd1 = np.median(array_rnd, axis=0)
var_rnd1 = np.var(array_rnd, axis=0)
std_rnd1 = np.std(array_rnd, axis=0)
per_rnd1 = np.percentile(array_rnd, [25, 50, 75], axis=0)

print("Агрегации по столбцам")
print("Sum:", sum_rnd1)
print("Mean:", avg_rnd1)
print("Median:", med_rnd1)
print("Variance:", var_rnd1)
print("Std:", std_rnd1)
print("Percentiles:\n", per_rnd1)
print(line)

# 4. Агрегации по строкам
sum_rnd2 = np.sum(array_rnd, axis=1)
avg_rnd2 = np.mean(array_rnd, axis=1)
med_rnd2 = np.median(array_rnd, axis=1)
var_rnd2 = np.var(array_rnd, axis=1)
std_rnd2 = np.std(array_rnd, axis=1)
per_rnd2 = np.percentile(array_rnd, [25, 50, 75], axis=1)

print("Агрегации по строкам")
print("Sum:", sum_rnd2)
print("Mean:", avg_rnd2)
print("Median:", med_rnd2)
print("Variance:", var_rnd2)
print("Std:", std_rnd2)
print("Percentiles:\n", per_rnd2)
print(line)

# 5. Работа с пропущенными значениями
nan_array = np.array([1, 3, 10, np.nan, 12, 30])

print("Массив с пропусками:", nan_array)
print("Количество пропусков:", np.sum(np.isnan(nan_array)))

# Обычные функции
print("\nОбычные функции:")
print("Mean:", np.mean(nan_array))
print("Median:", np.median(nan_array))
print("Std:", np.std(nan_array))

# Функции, игнорирующие NaN
mean_nan_array = np.nanmean(nan_array)
median_nan_array = np.nanmedian(nan_array)
std_nan_array = np.nanstd(nan_array)

print("\nФункции без учёта NaN:")
print("NanMean:", mean_nan_array)
print("NanMedian:", median_nan_array)
print("NanStd:", std_nan_array)
print(line)

# 6. Нормальное распределение и правило трёх сигм
norm_array = rnd.normal(100, 10, size=10000)

mean = np.mean(norm_array)
std = np.std(norm_array)

print("Размер выборки:", norm_array.size)
print("Mean:", mean)
print("Std:", std)
print(line)

# Проверка правила 1, 2 и 3 сигм
for k in [1, 2, 3]:
    L = mean - k * std
    U = mean + k * std

    mask = (norm_array >= L) & (norm_array <= U)
    percent = np.mean(mask) * 100

    print(f"{k} Sigma")
    print(f"Диапазон: [{L:.2f}, {U:.2f}]")
    print(f"Процент наблюдений: {percent:.2f}%")
    print(line)

# Поиск выбросов за пределами трёх сигм
L = mean - 3 * std
U = mean + 3 * std

outliers = norm_array[(norm_array < L) | (norm_array > U)]

print("Выбросы:", outliers)
print("Количество выбросов:", outliers.size)
print(f"Процент выбросов: {outliers.size / norm_array.size * 100:.2f}%")
