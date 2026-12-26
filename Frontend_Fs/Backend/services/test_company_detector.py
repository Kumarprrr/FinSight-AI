
from services.company_detector import detect_companies

# Test 1: Single company
question1 = "What is NVIDIA revenue in 2026?"

# Test 2: Multiple companies
question2 = "Compare NVIDIA and Apple revenue"

# Test 3: Another company
question3 = "What is Tesla revenue?"

# Test 4: Multiple companies
question4 = "Compare Microsoft and Amazon"

# Run tests
print("Test 1:", detect_companies(question1))
print("Test 2:", detect_companies(question2))
print("Test 3:", detect_companies(question3))
print("Test 4:", detect_companies(question4))
