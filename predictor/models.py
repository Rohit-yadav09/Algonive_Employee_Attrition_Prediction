from django.db import models


class Employee(models.Model):
    # Required fields (12 features used in prediction)
    age = models.IntegerField()
    marital_status = models.CharField(max_length=20)
    monthly_income = models.FloatField()
    daily_rate = models.IntegerField(null=True, blank=True)
    monthly_rate = models.IntegerField(null=True, blank=True)
    total_working_years = models.IntegerField()
    years_at_company = models.IntegerField()
    years_with_curr_manager = models.FloatField()
    environment_satisfaction = models.IntegerField()
    job_involvement = models.IntegerField()
    over_time = models.CharField(max_length=5)
    distance_from_home = models.IntegerField()
    
    # Optional fields (for additional data if needed)
    gender = models.CharField(max_length=10, null=True, blank=True)
    department = models.CharField(max_length=50, null=True, blank=True)
    job_role = models.CharField(max_length=50, null=True, blank=True)
    job_level = models.IntegerField(null=True, blank=True)
    business_travel = models.CharField(max_length=30, null=True, blank=True)
    percent_salary_hike = models.IntegerField(null=True, blank=True)
    stock_option_level = models.IntegerField(null=True, blank=True)
    years_in_current_role = models.IntegerField(null=True, blank=True)
    years_since_last_promotion = models.IntegerField(null=True, blank=True)
    num_companies_worked = models.IntegerField(null=True, blank=True)
    job_satisfaction = models.IntegerField(null=True, blank=True)
    work_life_balance = models.IntegerField(null=True, blank=True)
    relationship_satisfaction = models.IntegerField(null=True, blank=True)
    education = models.IntegerField(null=True, blank=True)
    education_field = models.CharField(max_length=50, null=True, blank=True)
    performance_rating = models.IntegerField(null=True, blank=True)
    training_times_last_year = models.IntegerField(null=True, blank=True)
    
    # Prediction
    attrition_risk = models.FloatField(null=True, blank=True)
    predicted_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Employee {self.id} - Risk: {self.attrition_risk:.2f}" if self.attrition_risk else f"Employee {self.id}"
