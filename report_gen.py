# report_gen.py
# Save this entire file as 'report_gen.py' in your project folder

import pandas as pd
import numpy as np
from datetime import datetime
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

class ProcurementReportGenerator:
    """
    Procurement Decision Report Generator with Variance Analysis
    """
    
    def __init__(self, price_series, trained_model, symbol="A0", model_config=None, holdout_test=None):
        self.price_series = price_series
        self.trained_model = trained_model
        self.symbol = symbol
        self.holdout_test = holdout_test
        self.current_price = price_series.iloc[-1]
        self.report_date = datetime.now()
        
        # Get commodity name from symbol
        self._set_commodity_name()
        
        # Extract config from model if available
        self._extract_model_config(model_config)
        
        # Generate forecast using the trained model
        self._generate_forecast()
        self._analyze_market()
        self._generate_recommendation()
        self._calculate_backtest()
    
    def _set_commodity_name(self):
        """Set commodity name based on symbol, for more contracts refer to https://akshare.akfamily.xyz/data/futures/futures.html"""
        commodity_names = {
            'A0': 'Soybean (Dou Yi)',
            'RB0': 'Rebar (Luo Wen Gang)',
            'PP0': 'Polypropylene',
            'WH0': 'Wheat (Qiang Mai)',
            'M0': 'Soybean Meal (Dou Po)',
            'C0': 'Corn (Yu Mi)',
            'I0': 'Iron Ore',
            'TA0': 'PTA',
            'MA0': 'Methanol',
            'RM0': 'Rapeseed Meal',
            'Y0': 'Soybean Oil',
            'P0': 'Palm Oil',
            'CF0': 'Cotton',
            'SR0': 'Sugar'
        }
        self.commodity_name = commodity_names.get(self.symbol, f"Futures ({self.symbol})")
    
    def _extract_model_config(self, model_config):
        """Extract model configuration"""
        if hasattr(self.trained_model, 'model') and hasattr(self.trained_model.model, 'order'):
            self.best_p, self.best_d, self.best_q = self.trained_model.model.order
        else:
            self.best_p, self.best_d, self.best_q = (1, 1, 1)
        
        if model_config and 'training_window' in model_config:
            self.best_window = model_config['training_window']
        else:
            self.best_window = min(120, len(self.price_series))
        
        if model_config and 'mae' in model_config:
            self.mae_model = model_config['mae']
        else:
            self.mae_model = None
    
    def _generate_forecast(self):
        """Generate 5-day forecast with variance"""
        try:
            forecast_result = self.trained_model.get_forecast(steps=5)
            self.forecast = forecast_result.predicted_mean
            self.forecast_ci_80 = forecast_result.conf_int(alpha=0.2)
            self.forecast_ci_95 = forecast_result.conf_int(alpha=0.05)
            
            self.prediction_std = forecast_result.se_mean
            self.prediction_variance = self.prediction_std ** 2
            
            self.predicted_prices = self.forecast.values
            self.lower_bounds_80 = self.forecast_ci_80.iloc[:, 0].values
            self.upper_bounds_80 = self.forecast_ci_80.iloc[:, 1].values
            self.lower_bounds_95 = self.forecast_ci_95.iloc[:, 0].values
            self.upper_bounds_95 = self.forecast_ci_95.iloc[:, 1].values
            self.std_errors = self.prediction_std.values
            self.variances = self.prediction_variance.values
            
        except Exception as e:
            print(f"Warning: get_forecast failed: {e}")
            self.forecast = self.trained_model.forecast(steps=5)
            self.predicted_prices = self.forecast.values
            if hasattr(self.trained_model, 'resid'):
                resid_std = self.trained_model.resid.std()
                self.std_errors = np.array([resid_std * np.sqrt(i+1) for i in range(5)])
                self.variances = self.std_errors ** 2
                self.lower_bounds_80 = self.predicted_prices - 1.28 * self.std_errors
                self.upper_bounds_80 = self.predicted_prices + 1.28 * self.std_errors
                self.lower_bounds_95 = self.predicted_prices - 1.96 * self.std_errors
                self.upper_bounds_95 = self.predicted_prices + 1.96 * self.std_errors
            else:
                self.std_errors = np.array([self.current_price * 0.02] * 5)
                self.variances = self.std_errors ** 2
                self.lower_bounds_80 = self.predicted_prices * 0.95
                self.upper_bounds_80 = self.predicted_prices * 1.05
                self.lower_bounds_95 = self.predicted_prices * 0.92
                self.upper_bounds_95 = self.predicted_prices * 1.08
        
        if hasattr(self.trained_model, 'resid'):
            self.residual_std = self.trained_model.resid.std()
        else:
            self.residual_std = self.std_errors[0]
        
        self.expected_change = (self.predicted_prices[-1] - self.current_price) / self.current_price * 100
        
        if len(self.variances) >= 2:
            self.variance_increase = (self.variances[-1] / self.variances[0] - 1) * 100
        else:
            self.variance_increase = 0
    
    def _analyze_market(self):
        """Analyze market conditions"""
        self.short_ma = self.price_series.iloc[-5:].mean()
        self.long_ma = self.price_series.iloc[-20:].mean()
        
        if self.short_ma > self.long_ma:
            self.trend = "Uptrend"
            self.trend_icon = "📈"
        elif self.short_ma < self.long_ma:
            self.trend = "Downtrend"
            self.trend_icon = "📉"
        else:
            self.trend = "Sideways"
            self.trend_icon = "➡️"
        
        self.volatility = self.price_series.iloc[-20:].pct_change().std() * np.sqrt(252) * 100
    
    def _generate_recommendation(self):
        """Generate procurement recommendation"""
        if self.expected_change > 1:
            self.action = "Accelerate Procurement"
            self.adjustment = "+20%"
            self.direction = "Up"
            self.direction_icon = "📈"
            self.detail = "Bring forward next week's procurement plan"
            
            if self.variance_increase > 50:
                self.action = "Cautious Increase"
                self.adjustment = "+10%"
                self.detail = "Increase cautiously due to high uncertainty"
                
        elif self.expected_change > 0:
            self.action = "Moderate Increase"
            self.adjustment = "+10%"
            self.direction = "Slightly Up"
            self.direction_icon = "↗️"
            self.detail = "Increase normal procurement by 10%"
        elif self.expected_change < -1:
            self.action = "Delay Procurement"
            self.adjustment = "-20%"
            self.direction = "Down"
            self.direction_icon = "📉"
            self.detail = "Purchase only minimum safety stock"
        elif self.expected_change < 0:
            self.action = "Reduce Procurement"
            self.adjustment = "-10%"
            self.direction = "Slightly Down"
            self.direction_icon = "↘️"
            self.detail = "Reduce procurement by 10%"
        else:
            self.action = "Maintain Current"
            self.adjustment = "0%"
            self.direction = "Flat"
            self.direction_icon = "➡️"
            self.detail = "Follow normal procurement plan"
        
        if abs(self.expected_change) > 2:
            self.confidence = "High"
        elif abs(self.expected_change) > 1:
            self.confidence = "Medium"
        else:
            self.confidence = "Low"
        
        self.avg_width_80 = (self.upper_bounds_80 - self.lower_bounds_80).mean()
        self.width_pct = self.avg_width_80 / self.current_price * 100
    
    def _calculate_backtest(self):
        """Calculate backtest performance"""
        self.test_mae = None
        self.direction_accuracy = None
        
        if self.holdout_test is not None and len(self.holdout_test) > 0:
            order = (self.best_p, self.best_d, self.best_q)
            history = self.price_series.iloc[-self.best_window-20:-20].copy()
            test_pred = []
            test_act = []
            
            for i in range(min(len(self.holdout_test), 20)):
                try:
                    m = ARIMA(history, order=order)
                    f = m.fit()
                    pred = f.forecast(steps=1)[0]
                    test_pred.append(pred)
                    test_act.append(self.holdout_test.iloc[i])
                    history = pd.concat([history, pd.Series([self.holdout_test.iloc[i]], index=[self.holdout_test.index[i]])])
                except:
                    continue
            
            if test_pred:
                self.test_mae = np.mean(np.abs(np.array(test_act) - np.array(test_pred)))
                if len(history) > len(test_pred):
                    hist_slice = history.iloc[-len(test_pred)-1:-1].values
                    if len(hist_slice) == len(test_pred):
                        self.direction_accuracy = np.mean((np.array(test_pred) > hist_slice) == (np.array(test_act) > hist_slice))
    
    def to_excel(self, filepath=None):
        """Generate Excel report with variance"""
        if filepath is None:
            filepath = f"reports/futures_report_{self.symbol}_{self.report_date.strftime('%Y%m%d_%H%M%S')}.xlsx"
        else:
            filepath = f"{filepath}/futures_report_{self.symbol}_{self.report_date.strftime('%Y%m%d_%H%M%S')}.xlsx"

        
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # Sheet 1: Forecast with Variance
            forecast_df = pd.DataFrame({
                'Trading Day': [f'Day {i+1}' for i in range(5)],
                'Forecast Price': [f"{p:.1f}" for p in self.predicted_prices],
                'Variance': [f"{v:.2f}" for v in self.variances],
                'Std Error': [f"{s:.2f}" for s in self.std_errors],
                'Lower Bound (80%)': [f"{l:.1f}" for l in self.lower_bounds_80],
                'Upper Bound (80%)': [f"{u:.1f}" for u in self.upper_bounds_80],
                'Lower Bound (95%)': [f"{l:.1f}" for l in self.lower_bounds_95],
                'Upper Bound (95%)': [f"{u:.1f}" for u in self.upper_bounds_95]
            })
            forecast_df.to_excel(writer, sheet_name='Forecast with Variance', index=False)
            
            # Sheet 2: Variance Analysis
            variance_df = pd.DataFrame({
                'Metric': ['Day 1 Variance', 'Day 5 Variance', 'Variance Increase', 
                          'Model Residual Std', 'Prediction Std (Day 5)', 'Risk Level'],
                'Value': [f"{self.variances[0]:.2f}", f"{self.variances[-1]:.2f}", 
                         f"{self.variance_increase:+.1f}%", f"{self.residual_std:.2f}",
                         f"{self.std_errors[-1]:.2f}",
                         "HIGH" if self.variance_increase > 50 else "MEDIUM" if self.variance_increase > 25 else "LOW"]
            })
            variance_df.to_excel(writer, sheet_name='Variance Analysis', index=False)
            
            # Sheet 3: Market Indicators
            market_df = pd.DataFrame({
                'Indicator': ['Current Price', '5-Day MA', '20-Day MA', 'Short-term Trend', 
                            'Annualized Volatility', 'Expected Change', 'Confidence Level'],
                'Value': [f"{self.current_price:.1f} CNY/ton", f"{self.short_ma:.1f} CNY/ton", 
                         f"{self.long_ma:.1f} CNY/ton", self.trend, f"{self.volatility:.1f}%",
                         f"{self.expected_change:+.1f}%", self.confidence]
            })
            market_df.to_excel(writer, sheet_name='Market Indicators', index=False)
            
            # Sheet 4: Procurement Recommendation
            recommendation_df = pd.DataFrame({
                'Item': ['Recommended Action', 'Order Adjustment', 'Execution Notes', 
                        'Confidence Interval Width', 'Risk Note'],
                'Content': [self.action, self.adjustment, self.detail, 
                           f"{self.width_pct:.1f}%",
                           f"Variance increased {self.variance_increase:.0f}%" if self.variance_increase > 30 else "Normal uncertainty level"]
            })
            recommendation_df.to_excel(writer, sheet_name='Recommendation', index=False)
            
            # Sheet 5: Model Configuration
            config_df = pd.DataFrame({
                'Parameter': ['Symbol', 'Commodity', 'ARIMA Order (p)', 'ARIMA Order (d)', 'ARIMA Order (q)', 
                            'Training Window', 'Forecast Horizon'],
                'Value': [self.symbol, self.commodity_name, self.best_p, self.best_d, self.best_q, 
                         f"{self.best_window} days", "5 trading days"]
            })
            if self.mae_model:
                config_df = pd.concat([config_df, pd.DataFrame({
                    'Parameter': ['Model MAE'], 'Value': [f"{self.mae_model:.2f} CNY/ton"]
                })], ignore_index=True)
            config_df.to_excel(writer, sheet_name='Model Configuration', index=False)
            
            # Sheet 6: Backtest Results (if available)
            if self.test_mae is not None:
                backtest_df = pd.DataFrame({
                    'Metric': ['Backtest MAE', 'Direction Accuracy', 'Sample Size'],
                    'Value': [f"{self.test_mae:.2f} CNY/ton", 
                             f"{self.direction_accuracy*100:.1f}%" if self.direction_accuracy else "N/A", 
                             len(self.holdout_test)]
                })
                backtest_df.to_excel(writer, sheet_name='Backtest Results', index=False)
        
        print(f"✅ Excel report saved: {filepath}")
        return filepath
    
    def to_markdown(self, filepath=None):
        """Generate Markdown report with variance"""
        if filepath is None:
            filepath = f"reports/futures_report_{self.symbol}_{self.report_date.strftime('%Y%m%d_%H%M%S')}.md"
        else:
            filepath = f"{filepath}/futures_report_{self.symbol}_{self.report_date.strftime('%Y%m%d_%H%M%S')}.md"
        
        # Determine risk level emoji
        if self.variance_increase > 50:
            risk_emoji = "🔴 HIGH"
        elif self.variance_increase > 25:
            risk_emoji = "🟡 MEDIUM"
        else:
            risk_emoji = "🟢 LOW"
        
        md_content = f"""# 🌾 {self.commodity_name} Futures Procurement Report

**Symbol:** {self.symbol}
**Generated:** {self.report_date.strftime('%Y-%m-%d %H:%M:%S')}

---

## 📊 Market Overview

| Indicator | Value |
|-----------|-------|
| Current Price | **{self.current_price:.1f} CNY/ton** |
| 5-Day Moving Average | {self.short_ma:.1f} CNY/ton |
| 20-Day Moving Average | {self.long_ma:.1f} CNY/ton |
| Short-term Trend | {self.trend_icon} {self.trend} |
| Annualized Volatility | {self.volatility:.1f}% |
| Expected Change | **{self.expected_change:+.1f}%** |
| Confidence Level | {self.confidence} |
"""
        if self.mae_model:
            md_content += f"| Model MAE | {self.mae_model:.2f} CNY/ton |\n"
        
        md_content += f"""
---

## 📈 5-Day Forecast with Variance Analysis

### Point Forecast & Confidence Intervals

| Day | Forecast | Variance | Std Error | 80% CI | 95% CI |
|-----|----------|----------|-----------|-------|-------|
"""
        for i in range(5):
            md_content += f"| Day {i+1} | {self.predicted_prices[i]:.1f} | {self.variances[i]:.2f} | {self.std_errors[i]:.2f} | [{self.lower_bounds_80[i]:.1f}-{self.upper_bounds_80[i]:.1f}] | [{self.lower_bounds_95[i]:.1f}-{self.upper_bounds_95[i]:.1f}] |\n"
        
        md_content += f"""
### Variance Summary

| Metric | Value |
|--------|-------|
| Day 1 Variance | {self.variances[0]:.2f} |
| Day 5 Variance | {self.variances[-1]:.2f} |
| Variance Increase | **{self.variance_increase:+.1f}%** |
| Model Residual Std | {self.residual_std:.2f} CNY/ton |
| Prediction Std (Day 5) | {self.std_errors[-1]:.2f} CNY/ton |
| Risk Level | {risk_emoji} |

> **Interpretation:** Variance measures forecast uncertainty. Higher variance = less confidence in the prediction.

---

## 🎯 Forecast Direction

| Metric | Value |
|--------|-------|
| Direction | {self.direction_icon} {self.direction} |
| Expected Change | **{self.expected_change:+.1f}%** |
| Confidence Level | {self.confidence} |

---

## 🛒 Procurement Recommendation

| Item | Recommendation |
|------|----------------|
| **Action** | **{self.action}** |
| Order Adjustment | {self.adjustment} |
| Execution Notes | {self.detail} |

"""
        if self.width_pct > 3 or self.variance_increase > 30:
            md_content += f"""
> ⚠️ **Risk Note**: 
> - Prediction interval width: {self.width_pct:.1f}%
> - Variance increase: {self.variance_increase:.1f}%
> - Consider batch purchasing and options hedging due to elevated uncertainty.
"""

        md_content += f"""
---

## ⚙️ Model Configuration

| Parameter | Value |
|-----------|-------|
| Symbol | {self.symbol} |
| Commodity | {self.commodity_name} |
| ARIMA Order | ({self.best_p}, {self.best_d}, {self.best_q}) |
| Training Window | {self.best_window} days |
| Forecast Horizon | 5 trading days |

"""

        if self.test_mae is not None:
            md_content += f"""
---

## 📉 Backtest Performance

| Metric | Value |
|--------|-------|
| Backtest MAE | {self.test_mae:.2f} CNY/ton |
| Direction Accuracy | {self.direction_accuracy*100:.1f}% |
| Sample Size | {len(self.holdout_test)} days |

"""

        md_content += f"""
---

## ✅ Weekly Action Checklist

- [ ] Confirm forecast direction ({self.direction_icon} {self.direction})
- [ ] **{self.action}**
- [ ] Check with treasury on fund availability
- [ ] Communicate with suppliers to lock prices
{"- [ ] Contact futures broker for options hedging (high variance alert)" if self.variance_increase > 30 else ""}
- [ ] Record this week's forecast for future review

---

*This report is for reference only. Decisions should be made based on actual business conditions.*

*Report generated by {self.commodity_name} ARIMA Forecast System*
"""
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md_content)
        
        print(f"✅ Markdown report saved: {filepath}")
        return filepath
    
    def generate_all(self, saved_folder="reports"):
        """Generate both Excel and Markdown reports"""


        excel_file = self.to_excel(saved_folder)
        md_file = self.to_markdown(saved_folder)
        
        print("\n" + "=" * 60)
        print(f"📋 REPORTS GENERATED FOR {self.symbol} - {self.commodity_name}")
        print("=" * 60)
        print(f"  📊 Excel:    {excel_file}")
        print(f"  📝 Markdown: {md_file}")
        print(f"\n  Variance Analysis Summary:")
        print(f"    - Day 1 Variance: {self.variances[0]:.4f}")
        print(f"    - Day 5 Variance: {self.variances[-1]:.4f}")
        print(f"    - Variance Growth: {self.variance_increase:+.1f}%")
        print("=" * 60)
        
        return {'excel': excel_file, 'markdown': md_file}


# ============================================================
# Convenience function for quick report generation
# ============================================================

def generate_report(price_series, trained_model, symbol="A0", **kwargs):
    """Convenience function to quickly generate a report"""
    generator = ProcurementReportGenerator(price_series, trained_model, symbol=symbol, **kwargs)
    return generator.generate_all()