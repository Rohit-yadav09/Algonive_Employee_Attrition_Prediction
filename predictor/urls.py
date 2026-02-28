from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('login/', views.user_login, name='login'),
    path('logout/', views.user_logout, name='logout'),
    path('predict/', views.predict_attrition, name='predict'),
    path('analytics/', views.analytics, name='analytics'),
    path('insights/', views.insights, name='insights'),
]
