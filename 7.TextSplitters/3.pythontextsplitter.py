from langchain_text_splitters import RecursiveCharacterTextSplitter, PythonCodeTextSplitter, Language

text = """
    from abc import ABC, abstractmethod
from datetime import datetime


# -------------------------------
# Base Class
# -------------------------------
class Employee(ABC):
    company_name = "TechNova Solutions"

    def __init__(self, emp_id, name, salary):
        self.__emp_id = emp_id          # Encapsulation
        self.name = name
        self._salary = salary

    @property
    def emp_id(self):
        return self.__emp_id

    @property
    def salary(self):
        return self._salary

    @salary.setter
    def salary(self, amount):
        if amount > 0:
            self._salary = amount
        else:
            print("Salary must be positive")

    @abstractmethod
    def calculate_bonus(self):
        pass

    def display_info(self):
        print(f"\nCompany : {Employee.company_name}")
        print(f"Employee ID : {self.emp_id}")
        print(f"Name : {self.name}")
        print(f"Salary : ₹{self.salary}")


# -------------------------------
# Derived Class - Developer
# -------------------------------
class Developer(Employee):
    def __init__(self, emp_id, name, salary, programming_language):
        super().__init__(emp_id, name, salary)
        self.programming_language = programming_language

    def calculate_bonus(self):
        return self.salary * 0.20

    def display_info(self):
        super().display_info()
        print(f"Role : Developer")
        print(f"Language : {self.programming_language}")
        print(f"Bonus : ₹{self.calculate_bonus()}")


# -------------------------------
# Derived Class - Manager
# -------------------------------
class Manager(Employee):
    def __init__(self, emp_id, name, salary, team_size):
        super().__init__(emp_id, name, salary)
        self.team_size = team_size

    def calculate_bonus(self):
        return self.salary * 0.35

    def display_info(self):
        super().display_info()
        print(f"Role : Manager")
        print(f"Team Size : {self.team_size}")
        print(f"Bonus : ₹{self.calculate_bonus()}")


# -------------------------------
# Utility Class
# -------------------------------
class Attendance:
    def __init__(self):
        self.records = {}

    def mark_attendance(self, employee):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.records[employee.emp_id] = current_time
        print(f"{employee.name} attendance marked at {current_time}")

    def show_records(self):
        print("\nAttendance Records")
        print("-" * 30)
        for emp_id, time in self.records.items():
            print(f"Employee ID {emp_id} -> {time}")


# -------------------------------
# Main Program
# -------------------------------
if __name__ == "__main__":

    # Creating objects
    dev1 = Developer(101, "Karthik", 70000, "Python")
    mgr1 = Manager(201, "Rahul", 120000, 8)

    # Polymorphism
    employees = [dev1, mgr1]

    for emp in employees:
        emp.display_info()

    # Attendance System
    attendance = Attendance()

    attendance.mark_attendance(dev1)
    attendance.mark_attendance(mgr1)

    attendance.show_records()
"""

splitter = PythonCodeTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

result = splitter.split_text(text)
print(result)