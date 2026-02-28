from django.contrib import admin
from .models import Employee


@admin.register(Employee)
class EmployeeAdmin(admin.ModelAdmin):
    list_display = ['job_role', 'department', 'attrition_risk', 'predicted_at']
    list_filter = ['department', 'job_role']
    search_fields = ['job_role', 'department']
