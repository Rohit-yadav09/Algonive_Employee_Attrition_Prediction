from django.core.management.base import BaseCommand
from predictor.ml_model import AttritionPredictor
import os


class Command(BaseCommand):
    help = 'Train the attrition prediction model'

    def add_arguments(self, parser):
        parser.add_argument(
            '--data',
            type=str,
            default='data/HR_Analytics.csv',
            help='Path to the training data CSV file'
        )

    def handle(self, *args, **options):
        data_path = options['data']
        
        if not os.path.exists(data_path):
            self.stdout.write(
                self.style.ERROR(f'Data file not found: {data_path}')
            )
            return
        
        self.stdout.write('Training multiple ML models...')
        
        predictor = AttritionPredictor()
        results = predictor.train(data_path)
        
        self.stdout.write(
            self.style.SUCCESS(f'\n✅ Training completed!')
        )
        self.stdout.write(f'\n🏆 Best Model: {results["best_model"].upper()}')
        
        self.stdout.write('\n📊 Model Comparison:')
        for model_name, metrics in results['results'].items():
            self.stdout.write(f'\n{model_name.upper()}:')
            self.stdout.write(f'  Accuracy: {metrics["accuracy"]:.4f}')
            self.stdout.write(f'  F1 Score: {metrics["f1_score"]:.4f}')
            self.stdout.write(f'  CV Score: {metrics["cv_score"]:.4f}')
