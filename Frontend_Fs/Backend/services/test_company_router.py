
from services.company_router import route_company_question


# Test 1: Single company
question1 = "What is NVIDIA revenue in 2026?"

# Test 2: Multiple companies
question2 = "Compare NVIDIA and Apple revenue"

# Test 3: Single company
question3 = "What is Tesla revenue?"

# Test 4: Multiple companies
question4 = "Compare Microsoft and Amazon"

# Test 5: No company
question5 = "What is the weather today?"


# Execute tests
print("Test 1:", route_company_question(question1))
print("Test 2:", route_company_question(question2))
print("Test 3:", route_company_question(question3))
print("Test 4:", route_company_question(question4))
print("Test 5:", route_company_question(question5))
