# Process the input and make a prediction
feature_values = [TG, ALT, HDL_C, Eosinophil, Ures, PA, RDW_SD, D_D, APTT, GLB, CCP, AST, ALB, UA, LCL_C, Arthralgia, P_LCR, WBC]

# Ensure that features are a 2D array (1 sample with n_features)
features = np.array([feature_values])  # This should be a 2D array with shape (1, n_features)

# If necessary, reshape the features array explicitly
features = features.reshape(1, -1)  # Ensuring the correct shape (1, n_features)

if st.button("Make Prediction"):  # If the prediction button is clicked
    try:
        # Predict the class and probabilities
        predicted_class = model.predict(features)[0]  # Predict the chronic brucellosis class
        predicted_proba = model.predict_proba(features)[0]  # Predict the probabilities for each class

        # Display the prediction results
        st.write(f"**Predicted Class:** {predicted_class}")  # Display predicted class
        st.write(f"**Prediction Probabilities:** {predicted_proba}")  # Display prediction probabilities

        # Generate advice based on the prediction result
        probability = predicted_proba[predicted_class] * 100  # Get the probability for the predicted class and convert to percentage

        if predicted_class == 1:  # If predicted as chronic brucellosis
            advice = (
                f"According to our model, your risk of chronic brucellosis is high. "
                f"The probability of you having chronic brucellosis is {probability:.1f}%. "
                "Although this is just a probability estimate, it suggests that you might have a higher risk of developing chronic brucellosis. "
                "I recommend that you consult an infectious disease specialist for further examination and assessment, "
                "to ensure you receive an accurate diagnosis and the appropriate treatment."
            )  # Advice for chronic brucellosis
        else:  # If predicted as no chronic brucellosis
            advice = (
                f"According to our model, your risk of chronic brucellosis is low. "
                f"The probability of you not having chronic brucellosis is {probability:.1f}%. "
                "Nevertheless, maintaining a healthy lifestyle is still very important to avoid any future health complications. "
                "I suggest that you continue monitoring your health and seek medical advice if you experience any unusual symptoms."
            )  # Advice for no chronic brucellosis

        st.write(advice)  # Display advice

        # Visualize the prediction probabilities
        sample_prob = {
            'Class_0': predicted_proba[0],  # Probability for Class 0 (no chronic brucellosis)
            'Class_1': predicted_proba[1]  # Probability for Class 1 (chronic brucellosis)
        }

        # Set figure size
        plt.figure(figsize=(10, 3))  # Set the figure size

        # Create bar chart
        bars = plt.barh(['Not Chronic', 'Chronic'], 
                        [sample_prob['Class_0'], sample_prob['Class_1']], 
                        color=['#512b58', '#fe346e'])  # Horizontal bar chart

        # Add title and labels, set font bold and increase font size
        plt.title("Prediction Probability for Brucellosis", fontsize=20, fontweight='bold')  # Title with bold font
        plt.xlabel("Probability", fontsize=14, fontweight='bold')  # X-axis label with bold font
        plt.ylabel("Classes", fontsize=14, fontweight='bold')  # Y-axis label with bold font

        # Add probability text labels, adjust position to avoid overlap, set font bold
        for i, v in enumerate([sample_prob['Class_0'], sample_prob['Class_1']]):  # Add probability labels
            plt.text(v + 0.0001, i, f"{v:.2f}", va='center', fontsize=14, color='black', fontweight='bold')  # Adjust label position

        # Hide other axes (top, right, bottom)
        plt.gca().spines['top'].set_visible(False)  # Hide top spine
        plt.gca().spines['right'].set_visible(False)  # Hide right spine

        # Show the plot
        st.pyplot(plt)  # Display the plot
    except Exception as e:
        st.write(f"An error occurred: {e}")  # Display error if any


