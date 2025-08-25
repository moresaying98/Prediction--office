import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the trained model
model = joblib.load('rf.pkl')  

# Define the feature options
Arthralgia_options = {
    1: 'No joint pain (0)',  # 无关节痛
    2: 'Single joint pain (1)',  # 单关节痛
    3: 'Multi-joint pain(2)',  # 多关节痛
   
}



# Streamlit UI
st.title("Brucellosis becomes chronic Predictor")  # 布病慢性化预测器

# Sidebar for input options
st.sidebar.header("Input Sample Data")  # 侧边栏输入样本数据

# 预测变量输入代码
import streamlit as st

# TG输入框 (Triglycerides) 
TG = st.sidebar.number_input("Triglycerides (TG):", min_value=0.0, max_value=1000.0, value=150.0, step=0.1)

# ALT输入框 (Alanine Aminotransferase) 
ALT = st.sidebar.number_input("Alanine Aminotransferase (ALT):", min_value=0.0, max_value=200.0, value=35.0, step=0.1)

# HDL-C输入框 (High-Density Lipoprotein Cholesterol) 
HDL_C = st.sidebar.number_input("High-Density Lipoprotein Cholesterol (HDL-C):", min_value=20.0, max_value=150.0, value=50.0, step=0.1)

# Eosinophil输入框 (Eosinophil count) 
Eosinophil = st.sidebar.number_input("Eosinophil Count:", min_value=0.0, max_value=500.0, value=80.0, step=0.1)

# Ures输入框 (Urea)
Ures = st.sidebar.number_input("Urea (Ures):", min_value=10.0, max_value=200.0, value=50.0, step=0.1)

# PA输入框 (Prothrombin Activity)
PA = st.sidebar.number_input("Prothrombin Activity (PA):", min_value=40.0, max_value=150.0, value=100.0, step=0.1)

# RDW-SD输入框 (Red Cell Distribution Width) 
RDW_SD = st.sidebar.number_input("Red Cell Distribution Width (RDW-SD):", min_value=30.0, max_value=70.0, value=40.0, step=0.1)

# D-D输入框 (D-Dimer) 
D_D = st.sidebar.number_input("D-Dimer (D-D):", min_value=0.0, max_value=10.0, value=0.5, step=0.1)

# APTT输入框 (Activated Partial Thromboplastin Time) 
APTT = st.sidebar.number_input("Activated Partial Thromboplastin Time (APTT):", min_value=20.0, max_value=100.0, value=30.0, step=0.1)

# GLB输入框 (Globulin)
GLB = st.sidebar.number_input("Globulin (GLB):", min_value=10.0, max_value=50.0, value=20.0, step=0.1)

# CCP输入框 (Anti-Cyclic Citrullinated Peptide)
CCP = st.sidebar.number_input("Anti-Cyclic Citrullinated Peptide (CCP):", min_value=0.0, max_value=500.0, value=50.0, step=0.1)

# AST输入框 (Aspartate Aminotransferase)
AST = st.sidebar.number_input("Aspartate Aminotransferase (AST):", min_value=0.0, max_value=200.0, value=35.0, step=0.1)

# ALB输入框 (Albumin)
ALB = st.sidebar.number_input("Albumin (ALB):", min_value=20.0, max_value=70.0, value=45.0, step=0.1)

# UA输入框 (Uric Acid)
UA = st.sidebar.number_input("Uric Acid (UA):", min_value=1.0, max_value=15.0, value=5.0, step=0.1)

# LCL-C输入框 (Low-Density Lipoprotein Cholesterol)
LCL_C = st.sidebar.number_input("Low-Density Lipoprotein Cholesterol (LCL-C):", min_value=20.0, max_value=200.0, value=100.0, step=0.1)

# Arthralgia输入框 (Joint Pain)
Arthralgia_options = {
    1: 'No joint pain (0)',  # 无关节痛
    2: 'Single joint pain (1)',  # 单关节痛
    3: 'Multi-joint pain(2)',  # 多关节痛
}
Arthralgia = st.sidebar.selectbox("Joint Pain Type (Arthralgia):", options=list(Arthralgia_options.keys()), format_func=lambda x: Arthralgia_options[x])

# P-LCR输入框 (Platelet-Large Cell Ratio)
P_LCR = st.sidebar.number_input("Platelet-Large Cell Ratio (P-LCR):", min_value=10.0, max_value=100.0, value=30.0, step=0.1)

# WBC输入框 (White Blood Cell Count)
WBC = st.sidebar.number_input("White Blood Cell Count (WBC):", min_value=1.0, max_value=50.0, value=6.0, step=0.1)

# Process the input and make a prediction
feature_values = [TG, ALT, HDL_C, Eosinophil, Ures, PA, RDW_SD, D_D,
       APTT, GLB, CCP, AST, ALB, UA, LCL_C, Arthralgia,
       P_LCR, WBC],# 收集所有输入的特征
features = np.array([feature_values])  # 转换为NumPy数组

if st.button("Make Prediction"):  # 如果点击了预测按钮
    # Predict the class and probabilities
    predicted_class = model.predict(features)[0]  # 预测布病慢性化类别
    predicted_proba = model.predict_proba(features)[0]  # 预测各类别的概率

    # Display the prediction results
    st.write(f"**Predicted Class:** {predicted_class}")  # 显示预测的类别
    st.write(f"**Prediction Probabilities:** {predicted_proba}")  # 显示各类别的预测概率

    # Generate advice based on the prediction result
    probability = predicted_proba[predicted_class] * 100  # 根据预测类别获取对应的概率，并转化为百分比

    if predicted_class == 1:  # 如果预测为慢布
        advice = (
            f"According to our model, your risk of Brucellosis becomes chronic is high. "
            f"The probability of you having Brucellosis becomes chronic disease is {probability:.1f}%. "
            "Although this is just a probability estimate, it suggests that you might have a higher risk of Brucellosis becomes chronic. "
            "I recommend that you contact a Infectious Diseases Department for further examination and assessment, "
            "to ensure you receive an accurate diagnosis and necessary treatment."
        )  # 如果预测为慢布，给出相关建议
    else:  # 如果预测为非慢布
        advice = (
            f"According to our model, your risk of Brucellosis becomes chronic is low. "
            f"The probability of you not having Brucellosis becomes chronic is {probability:.1f}%. "
            "Nevertheless, maintaining a healthy lifestyle is still very important. "
            "I suggest that you have regular health check-ups to monitor your Brucellosis progresses, "
            "and seek medical attention if you experience any discomfort."
        )  # 如果预测为非布病，给出相关建议
    st.write(advice)  # 显示建议

    # Visualize the prediction probabilities
    sample_prob = {
        'Class_0': predicted_proba[0],  # 类别0的概率
        'Class_1': predicted_proba[1]  # 类别1的概率
    }

    # Set figure size
    plt.figure(figsize=(10, 3))  # 设置图形大小

    # Create bar chart
    bars = plt.barh(['Not Sick', 'Sick'], 
                    [sample_prob['Class_0'], sample_prob['Class_1']], 
                    color=['#512b58', '#fe346e'])  # 绘制水平条形图

    # Add title and labels, set font bold and increase font size
    plt.title("Prediction Probability for Patient", fontsize=20, fontweight='bold')  # 添加图表标题，并设置字体大小和加粗
    plt.xlabel("Probability", fontsize=14, fontweight='bold')  # 添加X轴标签，并设置字体大小和加粗
    plt.ylabel("Classes", fontsize=14, fontweight='bold')  # 添加Y轴标签，并设置字体大小和加粗

    # Add probability text labels, adjust position to avoid overlap, set font bold
    for i, v in enumerate([sample_prob['Class_0'], sample_prob['Class_1']]):  # 为每个条形图添加概率文本标签
        plt.text(v + 0.0001, i, f"{v:.2f}", va='center', fontsize=14, color='black', fontweight='bold')  # 设置标签位置、字体加粗

    # Hide other axes (top, right, bottom)
    plt.gca().spines['top'].set_visible(False)  # 隐藏顶部边框
    plt.gca().spines['right'].set_visible(False)  # 隐藏右边框

    # Show the plot
    st.pyplot(plt)  # 显示图表
