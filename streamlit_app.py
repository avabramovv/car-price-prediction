import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title='Car Price Prediction',
    layout='wide'
)


@st.cache_resource
def load_model():
    path = Path(__file__).parent / 'car_price_model.pickle'

    with open(path, 'rb') as file:
        return pickle.load(file)


def prepare_features(df):
    X = df[features].copy()

    for col in ['mileage', 'engine', 'max_power']:
        X[col] = X[col].astype('string').str.split().str[0]

    return X.apply(pd.to_numeric, errors='coerce').astype(float)


car_model = load_model()
features = list(car_model.feature_names_in_)

st.title('Car Price Prediction')

prediction, model = st.tabs([
    'Предсказание',
    'Модель'
])

with prediction:
    st.header('Предсказание стоимости')

    mode = st.radio(
        'Способ ввода',
        ['Ручной ввод', 'Загрузка CSV'],
        horizontal=True
    )

    if mode == 'Ручной ввод':
        col1, col2 = st.columns(2)

        with col1:
            year = st.number_input(
                'Год выпуска', value=2015
            )
            km = st.number_input(
                'Пробег (км)', min_value=0, value=65000
            )
            mileage = st.number_input(
                'Экономичность', min_value=0.0, value=18.5
            )

        with col2:
            engine = st.number_input(
                'Объём двигателя (см³)', min_value=1, value=1197
            )
            power = st.number_input(
                'Мощность (bhp)', min_value=0.0, value=82.0
            )
            seats = st.number_input(
                'Количество мест', min_value=1, value=5
            )

        if st.button('Предсказать стоимость'):
            car = pd.DataFrame([{
                'year': year,
                'km_driven': km,
                'mileage': mileage,
                'engine': engine,
                'max_power': power,
                'seats': seats
            }])

            predicted_price = car_model.predict(car[features])[0]

            st.success(
                f'Предсказанная стоимость: {predicted_price:,.2f} ₹'
            )

    else:
        st.write('Необходимые столбцы:', ', '.join(features))

        uploaded_file = st.file_uploader(
            'Загрузите CSV-файл',
            type='csv'
        )

        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            X = prepare_features(df)

            df['predicted_price'] = car_model.predict(X)

            st.dataframe(df)

            st.download_button(
                'Скачать результаты',
                df.to_csv(index=False),
                file_name='predictions.csv',
                mime='text/csv'
            )

with model:
    st.header('Анализ модели')

    regressor = car_model.named_steps['model']

    st.write(type(regressor).__name__)

    col1, col2, col3 = st.columns(3)

    col1.metric('Alpha', regressor.alpha)
    col2.metric('L1 ratio', regressor.l1_ratio)
    col3.metric(
        'Свободный член',
        f'{regressor.intercept_:,.2f}'
    )

    coefficients = pd.Series(
        regressor.coef_,
        index=features,
        name='beta'
    )

    coefficients = coefficients.reindex(
        coefficients.abs().sort_values().index
    )

    st.subheader('Коэффициенты модели')

    fig, ax = plt.subplots(figsize=(9, 4))

    colors = [
        'tab:blue' if beta >= 0 else 'tab:red'
        for beta in coefficients
    ]

    ax.barh(
        coefficients.index,
        coefficients.values,
        color=colors
    )

    ax.axvline(0, color='black')
    ax.set_xlabel('Коэффициент β')

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(coefficients.to_frame())

    st.caption(
        'Коэффициенты относятся к стандартизированным признакам.'
    )
