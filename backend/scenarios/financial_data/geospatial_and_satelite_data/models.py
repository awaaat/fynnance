from django.db import models


class GeospatialFinancialAnalysis(models.Model):
    """
    Store historical portfolio analysis results for auditing & retraining.
    
    In production: Cache results in Redis for speed, store key analyses in DB.
    """
    user = models.ForeignKey('users.FynnancesUser', on_delete=models.CASCADE)
    job_id = models.CharField(max_length=255, unique=True, db_index=True)
    
    portfolio_json = models.JSONField(default=list)
    gwr_models = models.JSONField(default=dict)
    ndvi_summary = models.JSONField(default=dict)
    
    status = models.CharField(
        max_length=20,
        choices=[
            ('pending', 'Pending'),
            ('processing', 'Processing'),
            ('completed', 'Completed'),
            ('failed', 'Failed'),
        ],
        default='pending'
    )
    
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Geospatial Financial Analysis'
        verbose_name_plural = 'Geospatial Financial Analyses'
    
    def __str__(self):
        return f"Analysis {self.job_id} ({self.status})"