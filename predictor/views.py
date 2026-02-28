from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.decorators import login_required
from django.contrib.auth import authenticate, login, logout
from django.contrib import messages
import json
from .ml_model import AttritionPredictor
from .models import Employee


def user_login(request):
    """Login view"""
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        
        if user is not None:
            login(request, user)
            return redirect('dashboard')
        else:
            messages.error(request, 'Invalid username or password')
    
    return render(request, 'login.html')


def user_logout(request):
    """Logout view"""
    logout(request)
    return redirect('login')


@login_required(login_url='login')
def dashboard(request):
    """Main dashboard view with enhanced analytics from HR_Analytics.csv"""
    import pandas as pd
    
    predictor = AttritionPredictor()
    predictor.load_model()
    
    # Get feature importance from trained model
    feature_importance = predictor.get_feature_importance()
    
    # If model doesn't have feature importance, use our analyzed top 12
    if not feature_importance:
        feature_importance = [
            ('MonthlyIncome', 0.0749),
            ('OverTime', 0.0615),
            ('Age', 0.0580),
            ('DailyRate', 0.0570),
            ('TotalWorkingYears', 0.0501),
            ('MonthlyRate', 0.0482),
            ('DistanceFromHome', 0.0475),
            ('YearsAtCompany', 0.0416),
            ('YearsWithCurrManager', 0.0372),
            ('EnvironmentSatisfaction', 0.0302),
            ('JobInvolvement', 0.0271),
            ('MaritalStatus', 0.0237),
        ]
    
    # Load HR Analytics data for department analysis
    try:
        df = pd.read_csv('data/HR_Analytics.csv')
        
        # Department-wise attrition analysis
        dept_analysis = df.groupby('Department').agg({
            'Attrition': lambda x: (x == 'Yes').sum() / len(x)
        }).reset_index()
        dept_analysis.columns = ['department', 'avg_risk']
        dept_stats = dept_analysis.to_dict('records')
    except Exception as e:
        # Fallback data if CSV loading fails
        dept_stats = [
            {'department': 'Sales', 'avg_risk': 0.2067},
            {'department': 'Human Resources', 'avg_risk': 0.1905},
            {'department': 'Research & Development', 'avg_risk': 0.1375}
        ]
    
    # Get recent predictions from database
    recent_predictions = Employee.objects.all().order_by('-predicted_at')[:10]
    
    # Get statistics for charts
    total_predictions = Employee.objects.count()
    high_risk = Employee.objects.filter(attrition_risk__gte=0.6).count()
    medium_risk = Employee.objects.filter(attrition_risk__gte=0.3, attrition_risk__lt=0.6).count()
    low_risk = Employee.objects.filter(attrition_risk__lt=0.3).count()
    
    # Age group analysis from predictions
    from django.db.models import Avg, Count
    age_stats = []
    if total_predictions > 0:
        age_groups = [
            ('18-30', Employee.objects.filter(age__gte=18, age__lt=30)),
            ('30-40', Employee.objects.filter(age__gte=30, age__lt=40)),
            ('40-50', Employee.objects.filter(age__gte=40, age__lt=50)),
            ('50+', Employee.objects.filter(age__gte=50))
        ]
        for label, queryset in age_groups:
            count = queryset.count()
            if count > 0:
                avg_risk = queryset.aggregate(Avg('attrition_risk'))['attrition_risk__avg']
                age_stats.append({'label': label, 'count': count, 'avg_risk': avg_risk})
    
    # Salary vs Risk analysis
    salary_stats = []
    if total_predictions > 0:
        salary_groups = [
            ('< 3000', Employee.objects.filter(monthly_income__lt=3000)),
            ('3000-6000', Employee.objects.filter(monthly_income__gte=3000, monthly_income__lt=6000)),
            ('6000-10000', Employee.objects.filter(monthly_income__gte=6000, monthly_income__lt=10000)),
            ('10000+', Employee.objects.filter(monthly_income__gte=10000))
        ]
        for label, queryset in salary_groups:
            count = queryset.count()
            if count > 0:
                avg_risk = queryset.aggregate(Avg('attrition_risk'))['attrition_risk__avg']
                salary_stats.append({'label': label, 'count': count, 'avg_risk': avg_risk})
    
    context = {
        'feature_importance': feature_importance[:10],
        'recent_predictions': recent_predictions,
        'total_predictions': total_predictions,
        'high_risk': high_risk,
        'medium_risk': medium_risk,
        'low_risk': low_risk,
        'dept_stats': json.dumps(dept_stats),  # Convert to JSON string
        'age_stats': age_stats,
        'salary_stats': salary_stats,
        'username': request.user.username,
        'best_model': predictor.best_model_name if predictor.best_model_name else 'Logistic Regression',
    }
    
    return render(request, 'dashboard.html', context)


@login_required(login_url='login')
def retention_insights(request):
    """Key factors affecting employee retention"""
    predictor = AttritionPredictor()
    predictor.load_model()
    
    # Get feature importance
    feature_importance = predictor.get_feature_importance()
    
    # Get all employees
    all_employees = Employee.objects.all()
    
    # Analyze key factors
    from django.db.models import Avg, Count, Q
    
    # 1. Satisfaction Impact
    satisfaction_analysis = {
        'low': Employee.objects.filter(job_satisfaction__lte=2).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        ),
        'high': Employee.objects.filter(job_satisfaction__gte=3).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        )
    }
    
    # 2. Income Impact
    income_analysis = []
    income_ranges = [
        ('< 3000', 0, 3000),
        ('3000-6000', 3000, 6000),
        ('6000-10000', 6000, 10000),
        ('10000+', 10000, 100000)
    ]
    for label, min_val, max_val in income_ranges:
        data = Employee.objects.filter(
            monthly_income__gte=min_val,
            monthly_income__lt=max_val
        ).aggregate(avg_risk=Avg('attrition_risk'), count=Count('id'))
        if data['count']:
            income_analysis.append({
                'range': label,
                'avg_risk': data['avg_risk'],
                'count': data['count']
            })
    
    # 3. Tenure Impact
    tenure_analysis = []
    tenure_ranges = [
        ('0-2 years', 0, 2),
        ('2-5 years', 2, 5),
        ('5-10 years', 5, 10),
        ('10+ years', 10, 100)
    ]
    for label, min_val, max_val in tenure_ranges:
        data = Employee.objects.filter(
            years_at_company__gte=min_val,
            years_at_company__lt=max_val
        ).aggregate(avg_risk=Avg('attrition_risk'), count=Count('id'))
        if data['count']:
            tenure_analysis.append({
                'range': label,
                'avg_risk': data['avg_risk'],
                'count': data['count']
            })
    
    # 4. Work-Life Balance Impact
    wlb_analysis = {
        'poor': Employee.objects.filter(work_life_balance__lte=2).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        ),
        'good': Employee.objects.filter(work_life_balance__gte=3).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        )
    }
    
    # 5. Department-wise retention
    dept_retention = Employee.objects.values('department').annotate(
        avg_risk=Avg('attrition_risk'),
        count=Count('id'),
        high_risk=Count('id', filter=Q(attrition_risk__gte=0.6)),
        low_risk=Count('id', filter=Q(attrition_risk__lt=0.3))
    ).order_by('-avg_risk')
    
    context = {
        'feature_importance': feature_importance[:10],
        'satisfaction_analysis': satisfaction_analysis,
        'income_analysis': income_analysis,  # Raw data for HTML
        'income_analysis_json': json.dumps(income_analysis),  # JSON for JavaScript
        'tenure_analysis': tenure_analysis,  # Raw data for HTML
        'tenure_analysis_json': json.dumps(tenure_analysis),  # JSON for JavaScript
        'wlb_analysis': wlb_analysis,
        'dept_retention_list': list(dept_retention),  # Raw data for HTML
        'dept_retention': json.dumps(list(dept_retention)),  # JSON for JavaScript
        'total_employees': all_employees.count(),
        'username': request.user.username,
    }
    
    return render(request, 'insights.html', context)


@login_required(login_url='login')
def insights(request):
    """Key factors affecting employee retention"""
    predictor = AttritionPredictor()
    predictor.load_model()
    
    # Get feature importance
    feature_importance = predictor.get_feature_importance()
    
    # Get all employees
    all_employees = Employee.objects.all()
    
    # Analyze key factors
    from django.db.models import Avg, Count, Q
    
    # 1. Satisfaction Impact
    satisfaction_analysis = {
        'low': Employee.objects.filter(job_satisfaction__lte=2).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        ),
        'high': Employee.objects.filter(job_satisfaction__gte=3).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        )
    }
    
    # 2. Income Impact
    income_analysis = []
    income_ranges = [
        ('< 3000', 0, 3000),
        ('3000-6000', 3000, 6000),
        ('6000-10000', 6000, 10000),
        ('10000+', 10000, 100000)
    ]
    for label, min_val, max_val in income_ranges:
        data = Employee.objects.filter(
            monthly_income__gte=min_val,
            monthly_income__lt=max_val
        ).aggregate(avg_risk=Avg('attrition_risk'), count=Count('id'))
        if data['count']:
            income_analysis.append({
                'range': label,
                'avg_risk': data['avg_risk'],
                'count': data['count']
            })
    
    # 3. Tenure Impact
    tenure_analysis = []
    tenure_ranges = [
        ('0-2 years', 0, 2),
        ('2-5 years', 2, 5),
        ('5-10 years', 5, 10),
        ('10+ years', 10, 100)
    ]
    for label, min_val, max_val in tenure_ranges:
        data = Employee.objects.filter(
            years_at_company__gte=min_val,
            years_at_company__lt=max_val
        ).aggregate(avg_risk=Avg('attrition_risk'), count=Count('id'))
        if data['count']:
            tenure_analysis.append({
                'range': label,
                'avg_risk': data['avg_risk'],
                'count': data['count']
            })
    
    # 4. Work-Life Balance Impact
    wlb_analysis = {
        'poor': Employee.objects.filter(work_life_balance__lte=2).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        ),
        'good': Employee.objects.filter(work_life_balance__gte=3).aggregate(
            avg_risk=Avg('attrition_risk'), count=Count('id')
        )
    }
    
    # 5. Department-wise retention
    dept_retention = Employee.objects.values('department').annotate(
        avg_risk=Avg('attrition_risk'),
        count=Count('id'),
        high_risk=Count('id', filter=Q(attrition_risk__gte=0.6)),
        low_risk=Count('id', filter=Q(attrition_risk__lt=0.3))
    ).order_by('-avg_risk')
    
    # Generate dynamic recommendations based on analysis
    immediate_actions = []
    strategic_initiatives = []
    
    # Top feature importance
    if feature_importance:
        top_feature = feature_importance[0]
        feature_name = top_feature[0]
        feature_importance_pct = top_feature[1] * 100
        
        if 'Income' in feature_name or 'Rate' in feature_name:
            immediate_actions.append(f"Conduct salary benchmarking and address compensation gaps - {feature_name} is the top factor ({feature_importance_pct:.1f}% importance)")
        elif 'Satisfaction' in feature_name:
            immediate_actions.append(f"Launch quarterly satisfaction surveys with rapid response protocols - {feature_name} is critical ({feature_importance_pct:.1f}% importance)")
        elif 'OverTime' in feature_name:
            immediate_actions.append(f"Review and optimize overtime policies - {feature_name} is a key factor ({feature_importance_pct:.1f}% importance)")
    
    # Income-based recommendations
    if income_analysis:
        lowest_income = income_analysis[0]
        highest_income = income_analysis[-1]
        if lowest_income['avg_risk'] and highest_income['avg_risk']:
            risk_diff = (lowest_income['avg_risk'] - highest_income['avg_risk']) * 100
            if risk_diff > 10:
                immediate_actions.append(f"Address compensation gaps - Low income group shows {risk_diff:.1f}% higher attrition risk")
    
    # Tenure-based recommendations
    if tenure_analysis:
        new_hires = tenure_analysis[0]
        if new_hires['avg_risk'] and new_hires['avg_risk'] > 0.5:
            immediate_actions.append(f"Implement enhanced onboarding programs for new hires ({new_hires['range']}) - {new_hires['avg_risk']*100:.1f}% attrition risk")
            strategic_initiatives.append("Develop comprehensive 90-day onboarding program with mentorship")
    
    # Department-based recommendations
    dept_list = list(dept_retention)
    if dept_list:
        highest_risk_dept = dept_list[0]
        if highest_risk_dept['avg_risk'] and highest_risk_dept['avg_risk'] > 0.3:
            immediate_actions.append(f"Focus retention efforts on {highest_risk_dept['department']} department - {highest_risk_dept['avg_risk']*100:.1f}% average risk")
    
    # Strategic initiatives based on top factors
    if feature_importance:
        for feature, importance in feature_importance[:3]:
            if 'Years' in feature:
                strategic_initiatives.append("Implement milestone-based retention bonuses (2-year, 5-year marks)")
            elif 'Age' in feature:
                strategic_initiatives.append("Create targeted retention strategies for young professionals")
            elif 'Balance' in feature or 'Environment' in feature:
                strategic_initiatives.append("Introduce flexible work arrangements to improve work-life balance")
            elif 'Distance' in feature:
                strategic_initiatives.append("Consider remote work options or transportation benefits")
    
    # Add general strategic initiatives
    if not strategic_initiatives or len(strategic_initiatives) < 3:
        strategic_initiatives.extend([
            "Develop clear career progression paths and advancement opportunities",
            "Build positive organizational culture through regular engagement activities",
            "Implement continuous feedback and performance management system"
        ])
    
    # Ensure we have at least 3 immediate actions
    if len(immediate_actions) < 3:
        immediate_actions.extend([
            "Conduct exit interviews to identify specific pain points",
            "Review and enhance employee benefits package",
            "Establish regular one-on-one meetings between managers and team members"
        ])
    
    context = {
        'feature_importance': feature_importance[:10],
        'satisfaction_analysis': satisfaction_analysis,
        'income_analysis': income_analysis,  # Raw data for HTML
        'income_analysis_json': json.dumps(income_analysis),  # JSON for JavaScript
        'tenure_analysis': tenure_analysis,  # Raw data for HTML
        'tenure_analysis_json': json.dumps(tenure_analysis),  # JSON for JavaScript
        'wlb_analysis': wlb_analysis,
        'dept_retention_list': list(dept_retention),  # Raw data for HTML
        'dept_retention': json.dumps(list(dept_retention)),  # JSON for JavaScript
        'total_employees': all_employees.count(),
        'username': request.user.username,
        'immediate_actions': immediate_actions[:5],  # Top 5 immediate actions
        'strategic_initiatives': strategic_initiatives[:5],  # Top 5 strategic initiatives
    }
    
    return render(request, 'insights.html', context)


@login_required(login_url='login')
def analytics(request):
    """Combined analytics page with model performance and data insights"""
    import pandas as pd
    
    predictor = AttritionPredictor()
    predictor.load_model()
    
    # Get model comparison results
    model_results = predictor.get_model_comparison()
    
    # Sort models by F1 score
    if model_results:
        sorted_results = {}
        for name, metrics in sorted(
            model_results.items(),
            key=lambda x: x[1].get('f1_score', 0),
            reverse=True
        ):
            formatted_name = name.replace('_', ' ').title()
            sorted_results[formatted_name] = metrics
    else:
        sorted_results = {}
    
    # Load training data for analytics
    df = pd.read_csv('data/HR_Analytics.csv')
    
    # Attrition Count
    attrition_stats = {
        'stayed': int((df['Attrition'] == 'No').sum()),
        'left': int((df['Attrition'] == 'Yes').sum())
    }
    
    # Salary vs Attrition
    salary_ranges = [
        ('< ₹3000', 0, 3000),
        ('₹3000-6000', 3000, 6000),
        ('₹6000-10000', 6000, 10000),
        ('₹10000+', 10000, 100000)
    ]
    salary_stats = []
    for label, min_val, max_val in salary_ranges:
        subset = df[(df['MonthlyIncome'] >= min_val) & (df['MonthlyIncome'] < max_val)]
        if len(subset) > 0:
            attrition_rate = (subset['Attrition'] == 'Yes').sum() / len(subset)
            salary_stats.append({
                'range': label,
                'attrition_rate': float(attrition_rate)
            })
    
    # Age vs Attrition
    age_groups = [
        ('18-30', 18, 30),
        ('30-40', 30, 40),
        ('40-50', 40, 50),
        ('50+', 50, 100)
    ]
    age_stats = []
    for label, min_age, max_age in age_groups:
        subset = df[(df['Age'] >= min_age) & (df['Age'] < max_age)]
        if len(subset) > 0:
            attrition_rate = (subset['Attrition'] == 'Yes').sum() / len(subset)
            age_stats.append({
                'age_group': label,
                'attrition_rate': float(attrition_rate)
            })
    
    # Department Distribution
    dept_stats = []
    for dept in df['Department'].unique():
        count = len(df[df['Department'] == dept])
        dept_stats.append({
            'department': dept,
            'count': int(count)
        })
    
    # Job Role Distribution
    job_role_stats = []
    role_counts = df['JobRole'].value_counts().head(10)
    for role, count in role_counts.items():
        job_role_stats.append({
            'role': role,
            'count': int(count)
        })
    
    # Correlation Matrix
    df_numeric = df.copy()
    df_numeric['Attrition_Binary'] = (df_numeric['Attrition'] == 'Yes').astype(int)
    
    features = ['Age', 'YearsAtCompany', 'MonthlyIncome', 'JobSatisfaction', 
                'WorkLifeBalance', 'EnvironmentSatisfaction']
    
    correlation_matrix = []
    for feature in features:
        corr = df_numeric[feature].corr(df_numeric['Attrition_Binary'])
        correlation_matrix.append({
            'feature': feature,
            'correlation': float(corr)
        })
    
    correlation_matrix.sort(key=lambda x: abs(x['correlation']), reverse=True)
    
    context = {
        'model_results': sorted_results,
        'total_employees': Employee.objects.count(),
        'username': request.user.username,
        'best_model': list(sorted_results.keys())[0] if sorted_results else 'N/A',
        'attrition_stats': json.dumps(attrition_stats),
        'salary_stats': json.dumps(salary_stats),
        'age_stats': json.dumps(age_stats),
        'dept_stats': json.dumps(dept_stats),
        'job_role_stats': json.dumps(job_role_stats),
        'correlation_matrix': json.dumps(correlation_matrix),
    }
    
    return render(request, 'analytics.html', context)


@login_required(login_url='login')
@csrf_exempt
def predict_attrition(request):
    """API endpoint for attrition prediction - Using 12 key features"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            
            predictor = AttritionPredictor()
            predictor.load_model()
            
            # Predict
            risk_probability = predictor.predict(data)
            
            # Save to database with 12 key fields
            employee = Employee.objects.create(
                # Required fields (12 features)
                age=data.get('Age'),
                marital_status=data.get('MaritalStatus'),
                monthly_income=data.get('MonthlyIncome'),
                daily_rate=data.get('DailyRate'),
                monthly_rate=data.get('MonthlyRate'),
                total_working_years=data.get('TotalWorkingYears'),
                years_at_company=data.get('YearsAtCompany'),
                years_with_curr_manager=data.get('YearsWithCurrManager'),
                environment_satisfaction=data.get('EnvironmentSatisfaction'),
                job_involvement=data.get('JobInvolvement'),
                over_time=data.get('OverTime'),
                distance_from_home=data.get('DistanceFromHome'),
                attrition_risk=risk_probability
            )
            
            return JsonResponse({
                'success': True,
                'attrition_risk': float(risk_probability),
                'risk_level': 'High' if risk_probability > 0.6 else 'Medium' if risk_probability > 0.3 else 'Low',
                'model_used': predictor.best_model_name
            })
            
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': str(e)
            }, status=400)
    
    return render(request, 'predict.html')
