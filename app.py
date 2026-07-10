# 필요한 라이브러리 불러오기
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 한글 폰트 설정
plt.rc('font', family='Malgun Gothic')

# 마이너스(-) 기호 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False

# ---------------------------------------------------
# 웹앱 제목
# ---------------------------------------------------
st.title("📊 학생 성적 분석 및 예측")

st.write("CSV 파일을 업로드하면 데이터 분석과 성적 예측을 수행합니다.")

# ---------------------------------------------------
# CSV 파일 업로드
# ---------------------------------------------------
uploaded_file = st.file_uploader("CSV 파일 선택", type=["csv"])

# 파일이 업로드되면 실행
if uploaded_file is not None:

    # CSV 파일 읽기
    df = pd.read_csv(uploaded_file)

    # ---------------------------------------------------
    # 데이터프레임 출력
    # ---------------------------------------------------
    st.subheader("1. 데이터프레임")
    st.dataframe(df)

    # ---------------------------------------------------
    # 평균, 최댓값, 최솟값 출력
    # 숫자형 데이터만 계산
    # ---------------------------------------------------
    st.subheader("2. 기초 통계")

    st.write("### 평균")
    st.write(df.mean(numeric_only=True))

    st.write("### 최댓값")
    st.write(df.max(numeric_only=True))

    st.write("### 최솟값")
    st.write(df.min(numeric_only=True))

    # ---------------------------------------------------
    # 과목별 평균 그래프
    # ---------------------------------------------------
    st.subheader("3. 과목별 평균 그래프")

    subject_mean = df.mean(numeric_only=True)

    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(subject_mean.index, subject_mean.values)

    ax.set_xlabel("과목")
    ax.set_ylabel("평균")
    ax.set_title("과목별 평균")

    st.pyplot(fig)

    # ---------------------------------------------------
    # 산점도
    # attendance와 final의 관계 표시
    # ---------------------------------------------------
    st.subheader("4. 산점도")

    fig2, ax2 = plt.subplots(figsize=(6,4))

    ax2.scatter(df["attendance"], df["final"])

    ax2.set_xlabel("attendance")
    ax2.set_ylabel("final")
    ax2.set_title("Attendance vs Final")

    st.pyplot(fig2)

    # ---------------------------------------------------
    # 선형 회귀 모델
    # 입력 : attendance, assignment, midterm
    # 출력 : final
    # ---------------------------------------------------
    st.subheader("5. 선형 회귀 모델")

    # 입력 데이터(X)
    X = df[["attendance", "assignment", "midterm"]]

    # 정답 데이터(y)
    y = df["final"]

    # ---------------------------------------------------
    # 학습용 80%, 테스트용 20% 분리
    # ---------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # ---------------------------------------------------
    # 모델 생성
    # ---------------------------------------------------
    model = LinearRegression()

    # 모델 학습
    model.fit(X_train, y_train)

    # 테스트 데이터 예측
    y_pred = model.predict(X_test)

    # ---------------------------------------------------
    # 실제값과 예측값 비교
    # ---------------------------------------------------
    result = pd.DataFrame({
        "실제값": y_test.values,
        "예측값": y_pred
    })

    st.write("### 테스트 결과")
    st.dataframe(result)

    # ---------------------------------------------------
    # MAE 계산
    # ---------------------------------------------------
    mae = mean_absolute_error(y_test, y_pred)

    st.write("### 평균 절대 오차(MAE)")
    st.write(round(mae, 2))

    # ---------------------------------------------------
    # 사용자 입력으로 final 예측
    # ---------------------------------------------------
    st.subheader("6. Final 점수 예측")

    attendance = st.number_input(
        "Attendance",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

    assignment = st.number_input(
        "Assignment",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

    midterm = st.number_input(
        "Midterm",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

    # 버튼을 누르면 예측 수행
    if st.button("예측하기"):

        # 사용자 입력을 데이터프레임으로 생성
        new_data = pd.DataFrame({
            "attendance": [attendance],
            "assignment": [assignment],
            "midterm": [midterm]
        })

        # 예측
        prediction = model.predict(new_data)

        st.success(f"예상 Final 점수 : {prediction[0]:.2f}")

else:
    st.info("CSV 파일을 업로드하세요.")