import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')


def filter_data_group1(orders_df, consumption_df):
    """
    Фильтрация уже загруженных данных по заданным product_id для группы 1
    """
    target_products = [80, 81, 83, 86, 93, 94, 109, 110, 117, 118, 124, 
                       101, 102, 85, 1, 24, 26, 32, 37, 46, 47, 50, 67, 
                       45, 54, 56, 57, 58, 61, 70, 71]
    
    orders_filtered = orders_df[orders_df['product_id'].isin(target_products)].copy()
    consumption_filtered = consumption_df[consumption_df['product_id'].isin(target_products)].copy()
    
    if not pd.api.types.is_datetime64_any_dtype(orders_filtered['order_date']):
        orders_filtered['order_date'] = pd.to_datetime(orders_filtered['order_date'])
    if not pd.api.types.is_datetime64_any_dtype(orders_filtered['delivery_date']):
        orders_filtered['delivery_date'] = pd.to_datetime(orders_filtered['delivery_date'])
    if not pd.api.types.is_datetime64_any_dtype(consumption_filtered['consumption_date']):
        consumption_filtered['consumption_date'] = pd.to_datetime(consumption_filtered['consumption_date'])
    
    if 'year' not in orders_filtered.columns:
        orders_filtered['year'] = orders_filtered['delivery_date'].dt.year
        orders_filtered['month'] = orders_filtered['delivery_date'].dt.month
    
    if 'year' not in consumption_filtered.columns:
        consumption_filtered['year'] = consumption_filtered['consumption_date'].dt.year
        consumption_filtered['month'] = consumption_filtered['consumption_date'].dt.month
    
    print(f"Группа 1: Загружено заказов: {len(orders_filtered)}")
    print(f"Группа 1: Загружено потреблений: {len(consumption_filtered)}")
    print(f"Группа 1: товаров в списке: {len(target_products)}")
    
    return orders_filtered, consumption_filtered, target_products

def calculate_actual_2025_costs_group1(orders_df):
    """
    Расчет фактических затрат за 2025 год для группы 1
    """
    orders_2025 = orders_df[orders_df['year'] == 2025].copy()
    
    if len(orders_2025) == 0:
        return {}, {}
    
    actual_quantities = {}
    actual_amounts = {}
    
    for product_id in orders_df['product_id'].unique():
        product_orders = orders_2025[orders_2025['product_id'] == product_id]
        
        if len(product_orders) > 0:
            total_qty = product_orders['valid_delivered_qty'].sum()
            total_amount = product_orders['amount'].sum()
            
            actual_quantities[product_id] = total_qty
            actual_amounts[product_id] = total_amount
        else:
            actual_quantities[product_id] = 0
            actual_amounts[product_id] = 0
    
    return actual_quantities, actual_amounts

def calculate_avg_unit_price_group1(product_id, orders_df):
    """
    Расчет средней цены за единицу товара для группы 1
    """
    product_orders = orders_df[
        (orders_df['product_id'] == product_id) & 
        (orders_df['valid_delivered_qty'] > 0)
    ]
    
    if len(product_orders) == 0:
        return 0
    
    prices = product_orders['amount'] / product_orders['valid_delivered_qty']
    
    median_price = prices.median()
    if median_price > 0 and not np.isnan(median_price):
        prices = prices[
            (prices >= median_price * 0.5) & 
            (prices <= median_price * 2)
        ]
    
    if len(prices) == 0:
        return median_price if not np.isnan(median_price) else 0
    
    return prices.mean()

def calculate_optimal_order_quantity_group1(product_id, forecast_qty, orders_df):
    """
    Расчет оптимального размера заказа для группы 1
    """
    if forecast_qty == 0:
        return 0
    
    product_orders = orders_df[orders_df['product_id'] == product_id]
    
    if len(product_orders) > 0:
        order_sizes = product_orders['valid_delivered_qty']
        median_order = order_sizes.median()
        
        if median_order > 0:
            if forecast_qty < median_order * 3:
                return max(1, int(round(forecast_qty / 4)))
            else:
                return int(round(median_order))
    
    return max(1, int(round(forecast_qty / 4)))

def forecast_2026_quantities_group1(orders_df, consumption_df, actual_quantities_2025, actual_amounts_2025, avg_prices):
    """
    Прогноз количества товара на 2026 год для группы 1 с ограничением 15% по сумме
    """
    forecast_quantities = {}
    
    for product_id in actual_quantities_2025.keys():
        actual_qty_2025 = actual_quantities_2025.get(product_id, 0)
        actual_amount_2025 = actual_amounts_2025.get(product_id, 0)
        avg_price = avg_prices.get(product_id, 0)
        
        if actual_qty_2025 == 0 or actual_amount_2025 == 0:
            forecast_quantities[product_id] = 0
            continue
        
        product_orders = orders_df[
            (orders_df['product_id'] == product_id) & 
            (orders_df['year'] == 2025)
        ].sort_values('delivery_date')
        
        product_consumption = consumption_df[
            (consumption_df['product_id'] == product_id) & 
            (consumption_df['year'] == 2025)
        ]
        
        if len(product_orders) >= 4:
            order_frequency = len(product_orders)
            
            if order_frequency > 6:
                optimization_factor = 0.98 
            elif len(product_consumption) > 0 and product_consumption['qty'].std() > product_consumption['qty'].mean() * 0.5:
                optimization_factor = 0.99 
            else:
                optimization_factor = 0.97  
        else:
            optimization_factor = 0.995 
        
        forecast_qty = int(round(actual_qty_2025 * optimization_factor))
        forecast_amount = forecast_qty * avg_price
        
        if actual_amount_2025 > 0:
            amount_change_percent = (forecast_amount - actual_amount_2025) / actual_amount_2025 * 100
            if abs(amount_change_percent) > 15:
                if amount_change_percent > 0:
                    target_amount = actual_amount_2025 * 1.15
                    forecast_qty = int(round(target_amount / avg_price))
                else:
                    target_amount = actual_amount_2025 * 0.85
                    forecast_qty = int(round(target_amount / avg_price))
        
        forecast_quantities[product_id] = max(0, forecast_qty)
    
    return forecast_quantities

def calculate_monthly_distribution_qty_group1(product_id, forecast_qty_2026, consumption_df):
    """
    Распределение годового прогноза количества по месяцам для группы 1
    """
    if forecast_qty_2026 == 0:
        return [0] * 12
    
    monthly_consumption = consumption_df[
        (consumption_df['product_id'] == product_id) & 
        (consumption_df['year'] == 2025)
    ].groupby('month')['qty'].sum()
    
    if len(monthly_consumption) == 0:
        monthly_consumption = consumption_df[
            consumption_df['product_id'] == product_id
        ].groupby('month')['qty'].sum()
    
    if len(monthly_consumption) > 0:
        monthly_pattern = []
        for month in range(1, 13):
            if month in monthly_consumption.index:
                monthly_pattern.append(monthly_consumption[month])
            else:
                monthly_pattern.append(0)
        
        total_pattern = sum(monthly_pattern)
        if total_pattern > 0:
            monthly_pattern = [m / total_pattern for m in monthly_pattern]
        else:
            monthly_pattern = [1/12] * 12
    else:
        monthly_pattern = [1/12] * 12
    
    monthly_forecast_qty = [forecast_qty_2026 * p for p in monthly_pattern]
    
    monthly_forecast_qty = [int(round(q)) for q in monthly_forecast_qty]
    
    total = sum(monthly_forecast_qty)
    if total != forecast_qty_2026 and total > 0:
        diff = forecast_qty_2026 - total
        max_month_idx = np.argmax(monthly_forecast_qty)
        monthly_forecast_qty[max_month_idx] += diff
    
    return monthly_forecast_qty

def run_group1(orders_df, consumption_df):
    """
    Запуск расчетов для группы 1
    """
    print("\n" + "="*80)
    print("ГРУППА 1: РАСЧЕТЫ")
    print("="*80)
    
    orders_filtered, consumption_filtered, target_products = filter_data_group1(orders_df, consumption_df)
    
    actual_quantities, actual_amounts = calculate_actual_2025_costs_group1(orders_filtered)
    
    avg_prices = {}
    for product_id in target_products:
        avg_prices[product_id] = calculate_avg_unit_price_group1(product_id, orders_filtered)
    
    forecast_quantities = forecast_2026_quantities_group1(
        orders_filtered, consumption_filtered, actual_quantities, actual_amounts, avg_prices
    )
    
    results = []
    
    for product_id in target_products:
        if product_id not in actual_quantities:
            actual_quantities[product_id] = 0
            actual_amounts[product_id] = 0
            
        category_match = orders_filtered[orders_filtered['product_id'] == product_id]
        if len(category_match) > 0:
            product_category = category_match['product_category'].iloc[0]
        else:
            cons_match = consumption_filtered[consumption_filtered['product_id'] == product_id]
            product_category = cons_match['product_category'].iloc[0] if len(cons_match) > 0 else "Unknown"
        
        actual_qty = actual_quantities.get(product_id, 0)
        actual_amount = actual_amounts.get(product_id, 0)
        
        forecast_qty = forecast_quantities.get(product_id, 0)
        
        avg_price = avg_prices.get(product_id, 0)
        
        forecast_amount = forecast_qty * avg_price if avg_price > 0 else 0
        
        avg_daily = forecast_qty / 365 if forecast_qty > 0 else 0
        safety_stock = int(round(avg_daily * 14)) if avg_daily > 0 else 0
        rop = int(round(avg_daily * 21)) if avg_daily > 0 else 0
        
        order_qty = calculate_optimal_order_quantity_group1(product_id, forecast_qty, orders_filtered)
        
        monthly_forecast = calculate_monthly_distribution_qty_group1(product_id, forecast_qty, consumption_filtered)
        
        result = {
            'group': 1,
            'product_id': product_id,
            'product_category': product_category,
            'actual_2025_qty': actual_qty,
            'actual_2025_amount': round(actual_amount, 2),
            'forecast_2026_qty': forecast_qty,
            'forecast_2026_amount': round(forecast_amount, 2),
            'change_qty_percent': round(((forecast_qty / actual_qty - 1) * 100) if actual_qty > 0 else 0, 1),
            'change_amount_percent': round(((forecast_amount / actual_amount - 1) * 100) if actual_amount > 0 else 0, 1),
            'avg_price': round(avg_price, 2),
            'safety_stock': safety_stock,
            'rop': rop,
            'optimal_order_qty': order_qty
        }
        
        for i, qty in enumerate(monthly_forecast, 1):
            result[f'month_{i}_qty'] = qty
        
        results.append(result)
    
    print(f"Группа 1: обработано {len(results)} товаров")
    return results


class InventoryForecastModelGroup2:
    def __init__(self, orders_df, consumption_df):
        """
        Инициализация модели для группы 2
        """
        self.orders_df = orders_df.copy()
        self.consumption_df = consumption_df.copy()
        self.target_products = [76, 77, 78, 79, 87, 88, 89, 90, 
                                95, 96, 98, 99, 103, 104, 111, 112, 115, 119, 120, 
                                122, 126, 127, 6, 21, 25, 30, 31, 42, 43, 48, 63, 
                                64, 5, 34, 35, 36, 7, 8, 11, 12, 13, 14, 16, 17, 
                                18, 19, 27, 28, 29, 73]
        self.service_level = 1.65
        
    def filter_data(self):
        """
        Фильтрация данных по целевым продуктам
        """

        self.orders_df = self.orders_df[self.orders_df['product_id'].isin(self.target_products)]
        self.consumption_df = self.consumption_df[self.consumption_df['product_id'].isin(self.target_products)]
        
        if not pd.api.types.is_datetime64_any_dtype(self.orders_df['order_date']):
            self.orders_df['order_date'] = pd.to_datetime(self.orders_df['order_date'])
        if not pd.api.types.is_datetime64_any_dtype(self.orders_df['delivery_date']):
            self.orders_df['delivery_date'] = pd.to_datetime(self.orders_df['delivery_date'])
        if not pd.api.types.is_datetime64_any_dtype(self.consumption_df['consumption_date']):
            self.consumption_df['consumption_date'] = pd.to_datetime(self.consumption_df['consumption_date'])
        
        if 'year' not in self.orders_df.columns:
            self.orders_df['year'] = self.orders_df['delivery_date'].dt.year
            self.orders_df['month'] = self.orders_df['delivery_date'].dt.month
        
        if 'year' not in self.consumption_df.columns:
            self.consumption_df['year'] = self.consumption_df['consumption_date'].dt.year
            self.consumption_df['month'] = self.consumption_df['consumption_date'].dt.month
        
        print(f"Группа 2: товаров в списке: {len(self.target_products)}")
        return self.target_products
    
    def calculate_actual_2025_data(self):
        """
        Расчет фактических данных за 2025 год (количество и сумма)
        """
        orders_2025 = self.orders_df[self.orders_df['year'] == 2025].copy()
        
        if len(orders_2025) == 0:
            return {}, {}
        
        actual_quantities = {}
        actual_amounts = {}
        
        for product_id in self.target_products:
            product_orders = orders_2025[orders_2025['product_id'] == product_id]
            
            if len(product_orders) > 0:
                total_qty = int(product_orders['valid_delivered_qty'].sum())
                total_amount = product_orders['amount'].sum()
                
                actual_quantities[product_id] = total_qty
                actual_amounts[product_id] = total_amount
            else:
                actual_quantities[product_id] = 0
                actual_amounts[product_id] = 0
        
        return actual_quantities, actual_amounts
    
    def calculate_avg_unit_price(self, product_id):
        """
        Расчет средней цены за единицу товара
        """
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['valid_delivered_qty'] > 0)
        ].copy()
        
        if len(product_orders) == 0:
            return 0
        
        product_orders['price_per_unit'] = product_orders['amount'] / product_orders['valid_delivered_qty']
        
        prices = product_orders['price_per_unit']
        q1 = prices.quantile(0.25)
        q3 = prices.quantile(0.75)
        iqr = q3 - q1
        valid_prices = prices[(prices >= q1 - 1.5*iqr) & (prices <= q3 + 1.5*iqr)]
        
        if len(valid_prices) > 0:
            return valid_prices.mean()
        else:
            return prices.median() if not np.isnan(prices.median()) else 0
    
    def analyze_trend_2025(self, product_id):
        """
        Анализ тренда потребления во второй половине 2025 года
        """
        product_consumption = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ].sort_values('consumption_date')
        
        if len(product_consumption) < 6:
            return 0
        
        mid_point = len(product_consumption) // 2
        first_half = product_consumption.iloc[:mid_point]['qty'].sum()
        second_half = product_consumption.iloc[mid_point:]['qty'].sum()
        
        if first_half > 0:
            return (second_half - first_half) / first_half
        return 0
    
    def calculate_optimal_reduction_factor(self, product_id, actual_qty_2025, trend):
        """
        Расчет оптимального коэффициента снижения для каждого товара
        """
        if actual_qty_2025 == 0:
            return 1.0
        
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['year'] == 2025)
        ]
        
        order_frequency = len(product_orders)
        
        product_consumption = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ]
        
        if len(product_consumption) > 3:
            consumption_std = product_consumption['qty'].std()
            consumption_mean = product_consumption['qty'].mean()
            demand_variation = consumption_std / consumption_mean if consumption_mean > 0 else 0
        else:
            demand_variation = 0.3
        
        if order_frequency > 8: 
            reduction = 0.98  
        elif order_frequency > 5: 
            reduction = 0.985  
        elif demand_variation < 0.2:  
            reduction = 0.97  
        elif demand_variation > 0.5:  
            reduction = 0.99 
        else:
            reduction = 0.98  
        
        if trend < -0.15: 
            reduction *= 0.99
        elif trend > 0.15:  
            reduction *= 1.01 
        
        return reduction
    
    def forecast_2026_quantities(self, actual_quantities_2025, actual_amounts_2025, avg_prices):
        """
        Прогноз количества товара на 2026 год с оптимизацией и ограничением 15% по сумме
        """
        forecast_quantities = {}
        
        for product_id in self.target_products:
            actual_qty = actual_quantities_2025.get(product_id, 0)
            actual_amount = actual_amounts_2025.get(product_id, 0)
            avg_price = avg_prices.get(product_id, 0)
            
            if actual_qty == 0 or actual_amount == 0:
                forecast_quantities[product_id] = 0
                continue
            
            trend = self.analyze_trend_2025(product_id)
            
            reduction_factor = self.calculate_optimal_reduction_factor(
                product_id, actual_qty, trend
            )
            
            forecast_qty = int(round(actual_qty * reduction_factor))
            forecast_amount = forecast_qty * avg_price
            
            if actual_amount > 0:
                amount_change_percent = (forecast_amount - actual_amount) / actual_amount * 100
                if abs(amount_change_percent) > 15:
                    if amount_change_percent > 0:
                        target_amount = actual_amount * 1.15
                        forecast_qty = int(round(target_amount / avg_price))
                    else:
                        target_amount = actual_amount * 0.85
                        forecast_qty = int(round(target_amount / avg_price))
            
            min_qty = max(1, int(actual_qty * 0.85))
            forecast_qty = max(min_qty, forecast_qty)
            
            forecast_quantities[product_id] = forecast_qty
        
        return forecast_quantities
    
    def calculate_monthly_pattern(self, product_id):
        """
        Расчет помесячного паттерна распределения на основе 2025 года
        """
        consumption_2025 = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ]
        
        if len(consumption_2025) > 0:

            monthly = consumption_2025.groupby('month')['qty'].sum()
            
            pattern = []
            for month in range(1, 13):
                if month in monthly.index:
                    pattern.append(monthly[month])
                else:
                    pattern.append(0)
            
            total = sum(pattern)
            if total > 0:
                return [p / total for p in pattern]
        
        all_consumption = self.consumption_df[self.consumption_df['product_id'] == product_id]
        if len(all_consumption) > 0:
            monthly = all_consumption.groupby('month')['qty'].sum()
            pattern = []
            for month in range(1, 13):
                if month in monthly.index:
                    pattern.append(monthly[month])
                else:
                    pattern.append(0)
            
            total = sum(pattern)
            if total > 0:
                return [p / total for p in pattern]
        
        return [1/12] * 12
    
    def calculate_lead_time(self, product_id):
        """
        Расчет среднего времени поставки
        """
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['valid_delivered_qty'] > 0)
        ].copy()
        
        if len(product_orders) == 0:
            return 14
        
        product_orders['lead_time'] = (product_orders['delivery_date'] - product_orders['order_date']).dt.days
        product_orders = product_orders[product_orders['lead_time'] > 0]
        
        if len(product_orders) == 0:
            return 14
        
        return product_orders['lead_time'].mean()
    
    def calculate_safety_stock(self, product_id, forecast_qty):
        """
        Расчет страхового запаса
        """
        if forecast_qty == 0:
            return 0
        
        avg_lead_time = self.calculate_lead_time(product_id)
        
        consumption = self.consumption_df[self.consumption_df['product_id'] == product_id]
        if len(consumption) > 3:
            demand_std = consumption['qty'].std()
            demand_mean = consumption['qty'].mean()
            demand_variation = demand_std / demand_mean if demand_mean > 0 else 0.3
        else:
            demand_variation = 0.3
        
        avg_daily = forecast_qty / 365
        z_score = 1.65
        safety_stock = z_score * avg_daily * np.sqrt(avg_lead_time) * demand_variation
        
        return int(round(max(1, safety_stock)))
    
    def calculate_rop(self, product_id, forecast_qty, safety_stock):
        """
        Расчет точки перезаказа
        """
        if forecast_qty == 0:
            return 0
        
        avg_lead_time = self.calculate_lead_time(product_id)
        avg_daily = forecast_qty / 365
        rop = avg_daily * avg_lead_time + safety_stock
        
        return int(round(max(1, rop)))
    
    def calculate_optimal_order_qty(self, product_id, forecast_qty):
        """
        Расчет оптимального размера заказа
        """
        if forecast_qty == 0:
            return 0
        
        product_orders = self.orders_df[self.orders_df['product_id'] == product_id]
        
        if len(product_orders) > 0:
            median_order = product_orders['valid_delivered_qty'].median()
            
            if not np.isnan(median_order) and median_order > 0:
                if median_order > forecast_qty / 2:
                    return int(round(forecast_qty / 4))
                return int(round(median_order))
        
        return int(round(forecast_qty / 4))
    
    def run_group2(self):
        """
        Запуск расчетов для группы 2
        """
        print("\n" + "="*80)
        print("ГРУППА 2: РАСЧЕТЫ")
        print("="*80)
        
        self.filter_data()
        
        actual_quantities_2025, actual_amounts_2025 = self.calculate_actual_2025_data()
        
        avg_prices = {}
        for product_id in self.target_products:
            avg_prices[product_id] = self.calculate_avg_unit_price(product_id)
        
        forecast_quantities_2026 = self.forecast_2026_quantities(
            actual_quantities_2025, actual_amounts_2025, avg_prices
        )
        
        results = []
        
        for product_id in self.target_products:
            cat_match = self.orders_df[self.orders_df['product_id'] == product_id]
            if len(cat_match) > 0:
                product_category = str(cat_match['product_category'].iloc[0])
            else:
                cat_match = self.consumption_df[self.consumption_df['product_id'] == product_id]
                product_category = str(cat_match['product_category'].iloc[0]) if len(cat_match) > 0 else "Unknown"
            
            actual_qty = actual_quantities_2025.get(product_id, 0)
            actual_amount = actual_amounts_2025.get(product_id, 0)
            
            forecast_qty = forecast_quantities_2026.get(product_id, 0)
            
            avg_price = avg_prices.get(product_id, 0)
            
            forecast_amount = forecast_qty * avg_price if avg_price > 0 else 0
            
            safety_stock = self.calculate_safety_stock(product_id, forecast_qty)
            rop = self.calculate_rop(product_id, forecast_qty, safety_stock)
            
            optimal_order_qty = self.calculate_optimal_order_qty(product_id, forecast_qty)
            
            pattern = self.calculate_monthly_pattern(product_id)
            monthly_forecast = [int(round(forecast_qty * p)) for p in pattern]
            
            total = sum(monthly_forecast)
            if total != forecast_qty and total > 0:
                diff = forecast_qty - total
                max_idx = np.argmax(monthly_forecast)
                monthly_forecast[max_idx] += diff
            
            result = {
                'group': 2,
                'product_id': product_id,
                'product_category': product_category,
                'actual_2025_qty': actual_qty,
                'actual_2025_amount': round(actual_amount, 2),
                'forecast_2026_qty': forecast_qty,
                'forecast_2026_amount': round(forecast_amount, 2),
                'change_qty_percent': round(((forecast_qty / actual_qty - 1) * 100) if actual_qty > 0 else 0, 1),
                'change_amount_percent': round(((forecast_amount / actual_amount - 1) * 100) if actual_amount > 0 else 0, 1),
                'avg_price': round(avg_price, 2),
                'safety_stock': safety_stock,
                'rop': rop,
                'optimal_order_qty': optimal_order_qty
            }
            
            for i, qty in enumerate(monthly_forecast, 1):
                result[f'month_{i}_qty'] = qty
            
            results.append(result)
        
        print(f"Группа 2: обработано {len(results)} товаров")
        return results


class InventoryForecastModelGroup3:
    def __init__(self, orders_df, consumption_df):
        """
        Инициализация модели для группы 3
        """
        self.orders_df = orders_df.copy()
        self.consumption_df = consumption_df.copy()
        self.target_products = [84, 91, 92, 100, 107, 108, 116, 123, 
                                2, 3, 15, 23, 39, 40, 41, 44, 53]
        
    def filter_data(self):
        """
        Фильтрация данных по заданным product_id
        """
        self.orders_df = self.orders_df[self.orders_df['product_id'].isin(self.target_products)]
        self.consumption_df = self.consumption_df[self.consumption_df['product_id'].isin(self.target_products)]
        
        if not pd.api.types.is_datetime64_any_dtype(self.orders_df['order_date']):
            self.orders_df['order_date'] = pd.to_datetime(self.orders_df['order_date'])
        if not pd.api.types.is_datetime64_any_dtype(self.orders_df['delivery_date']):
            self.orders_df['delivery_date'] = pd.to_datetime(self.orders_df['delivery_date'])
        if not pd.api.types.is_datetime64_any_dtype(self.consumption_df['consumption_date']):
            self.consumption_df['consumption_date'] = pd.to_datetime(self.consumption_df['consumption_date'])
        
        if 'year' not in self.orders_df.columns:
            self.orders_df['year'] = self.orders_df['delivery_date'].dt.year
            self.orders_df['month'] = self.orders_df['delivery_date'].dt.month
        
        if 'year' not in self.consumption_df.columns:
            self.consumption_df['year'] = self.consumption_df['consumption_date'].dt.year
            self.consumption_df['month'] = self.consumption_df['consumption_date'].dt.month
        
        print(f"Группа 3: товаров в списке: {len(self.target_products)}")
        return self.target_products
    
    def calculate_actual_2025_data(self):
        """
        Расчет фактических данных за 2025 год (количество и сумма)
        """
        orders_2025 = self.orders_df[self.orders_df['year'] == 2025].copy()
        
        if len(orders_2025) == 0:
            return {}, {}
        
        actual_quantities = {}
        actual_amounts = {}
        
        for product_id in self.target_products:
            product_orders = orders_2025[orders_2025['product_id'] == product_id]
            
            if len(product_orders) > 0:
                total_qty = int(product_orders['valid_delivered_qty'].sum())
                total_amount = product_orders['amount'].sum()
                
                actual_quantities[product_id] = total_qty
                actual_amounts[product_id] = total_amount
            else:
                actual_quantities[product_id] = 0
                actual_amounts[product_id] = 0
        
        return actual_quantities, actual_amounts
    
    def calculate_avg_unit_price(self, product_id):
        """
        Расчет средней цены за единицу товара
        """
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['valid_delivered_qty'] > 0)
        ].copy()
        
        if len(product_orders) == 0:
            return 0
        
        product_orders['price_per_unit'] = product_orders['amount'] / product_orders['valid_delivered_qty']
        
        prices = product_orders['price_per_unit']
        q1 = prices.quantile(0.25)
        q3 = prices.quantile(0.75)
        iqr = q3 - q1
        valid_prices = prices[(prices >= q1 - 1.5*iqr) & (prices <= q3 + 1.5*iqr)]
        
        if len(valid_prices) > 0:
            return valid_prices.mean()
        else:
            return prices.median() if not np.isnan(prices.median()) else 0
    
    def analyze_trend_2025(self, product_id):
        """
        Анализ тренда потребления во второй половине 2025 года
        """
        product_consumption = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ].sort_values('consumption_date')
        
        if len(product_consumption) < 6:
            return 0
        
        mid_point = len(product_consumption) // 2
        first_half = product_consumption.iloc[:mid_point]['qty'].sum()
        second_half = product_consumption.iloc[mid_point:]['qty'].sum()
        
        if first_half > 0:
            return (second_half - first_half) / first_half
        return 0
    
    def calculate_optimal_reduction_factor(self, product_id, actual_qty_2025, trend):
        """
        Расчет оптимального коэффициента снижения для каждого товара
        """
        if actual_qty_2025 == 0:
            return 1.0
        
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['year'] == 2025)
        ]
        
        order_frequency = len(product_orders)
        
        product_consumption = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ]
        
        if len(product_consumption) > 3:
            consumption_std = product_consumption['qty'].std()
            consumption_mean = product_consumption['qty'].mean()
            demand_variation = consumption_std / consumption_mean if consumption_mean > 0 else 0
        else:
            demand_variation = 0.3
        

        if order_frequency > 8:
            reduction = 0.98  
        elif order_frequency > 5:
            reduction = 0.985  
        elif demand_variation < 0.2:
            reduction = 0.97  
        elif demand_variation > 0.5:
            reduction = 0.99  
        else:
            reduction = 0.98  
        

        if trend < -0.15:
            reduction *= 0.99
        elif trend > 0.15:
            reduction *= 1.01
        
        return reduction
    
    def forecast_2026_quantities(self, actual_quantities_2025, actual_amounts_2025, avg_prices):
        """
        Прогноз количества товара на 2026 год с оптимизацией и ограничением 15% по сумме
        """
        forecast_quantities = {}
        
        for product_id in self.target_products:
            actual_qty = actual_quantities_2025.get(product_id, 0)
            actual_amount = actual_amounts_2025.get(product_id, 0)
            avg_price = avg_prices.get(product_id, 0)
            
            if actual_qty == 0 or actual_amount == 0:
                forecast_quantities[product_id] = 0
                continue
            
            trend = self.analyze_trend_2025(product_id)
            

            reduction_factor = self.calculate_optimal_reduction_factor(
                product_id, actual_qty, trend
            )
            
            forecast_qty = int(round(actual_qty * reduction_factor))
            forecast_amount = forecast_qty * avg_price
            
            if actual_amount > 0:
                amount_change_percent = (forecast_amount - actual_amount) / actual_amount * 100
                if abs(amount_change_percent) > 15:
                    if amount_change_percent > 0:
                        target_amount = actual_amount * 1.15
                        forecast_qty = int(round(target_amount / avg_price))
                    else:
                        target_amount = actual_amount * 0.85
                        forecast_qty = int(round(target_amount / avg_price))
            
            min_qty = max(1, int(actual_qty * 0.85))
            forecast_qty = max(min_qty, forecast_qty)
            
            forecast_quantities[product_id] = forecast_qty
        
        return forecast_quantities
    
    def calculate_monthly_pattern(self, product_id):
        """
        Расчет помесячного паттерна распределения на основе 2025 года
        """
        consumption_2025 = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ]
        
        if len(consumption_2025) > 0:
            monthly = consumption_2025.groupby('month')['qty'].sum()
            
            pattern = []
            for month in range(1, 13):
                if month in monthly.index:
                    pattern.append(monthly[month])
                else:
                    pattern.append(0)
            
            total = sum(pattern)
            if total > 0:
                return [p / total for p in pattern]
        
        all_consumption = self.consumption_df[self.consumption_df['product_id'] == product_id]
        if len(all_consumption) > 0:
            monthly = all_consumption.groupby('month')['qty'].sum()
            pattern = []
            for month in range(1, 13):
                if month in monthly.index:
                    pattern.append(monthly[month])
                else:
                    pattern.append(0)
            
            total = sum(pattern)
            if total > 0:
                return [p / total for p in pattern]
        
        return [1/12] * 12
    
    def calculate_lead_time(self, product_id):
        """
        Расчет среднего времени поставки
        """
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['valid_delivered_qty'] > 0)
        ].copy()
        
        if len(product_orders) == 0:
            return 14
        
        product_orders['lead_time'] = (product_orders['delivery_date'] - product_orders['order_date']).dt.days
        product_orders = product_orders[product_orders['lead_time'] > 0]
        
        if len(product_orders) == 0:
            return 14
        
        return product_orders['lead_time'].mean()
    
    def calculate_safety_stock(self, product_id, forecast_qty):
        """
        Расчет страхового запаса
        """
        if forecast_qty == 0:
            return 0
        
        avg_lead_time = self.calculate_lead_time(product_id)
        
        consumption = self.consumption_df[self.consumption_df['product_id'] == product_id]
        if len(consumption) > 3:
            demand_std = consumption['qty'].std()
            demand_mean = consumption['qty'].mean()
            demand_variation = demand_std / demand_mean if demand_mean > 0 else 0.3
        else:
            demand_variation = 0.3
        
        avg_daily = forecast_qty / 365
        z_score = 1.65
        safety_stock = z_score * avg_daily * np.sqrt(avg_lead_time) * demand_variation
        
        return int(round(max(1, safety_stock)))
    
    def calculate_rop(self, product_id, forecast_qty, safety_stock):
        """
        Расчет точки перезаказа
        """
        if forecast_qty == 0:
            return 0
        
        avg_lead_time = self.calculate_lead_time(product_id)
        avg_daily = forecast_qty / 365
        rop = avg_daily * avg_lead_time + safety_stock
        
        return int(round(max(1, rop)))
    
    def calculate_optimal_order_qty(self, product_id, forecast_qty):
        """
        Расчет оптимального размера заказа
        """
        if forecast_qty == 0:
            return 0
        
        product_orders = self.orders_df[self.orders_df['product_id'] == product_id]
        
        if len(product_orders) > 0:
            median_order = product_orders['valid_delivered_qty'].median()
            
            if not np.isnan(median_order) and median_order > 0:
                if median_order > forecast_qty / 2:
                    return int(round(forecast_qty / 4))
                return int(round(median_order))
        
        return int(round(forecast_qty / 4))
    
    def run_group3(self):
        """
        Запуск расчетов для группы 3
        """
        print("\n" + "="*80)
        print("ГРУППА 3: РАСЧЕТЫ")
        print("="*80)
        
        self.filter_data()
        
        actual_quantities_2025, actual_amounts_2025 = self.calculate_actual_2025_data()
        
        avg_prices = {}
        for product_id in self.target_products:
            avg_prices[product_id] = self.calculate_avg_unit_price(product_id)
        
        forecast_quantities_2026 = self.forecast_2026_quantities(
            actual_quantities_2025, actual_amounts_2025, avg_prices
        )
        
        results = []
        
        for product_id in self.target_products:
            cat_match = self.orders_df[self.orders_df['product_id'] == product_id]
            if len(cat_match) > 0:
                product_category = int(cat_match['product_category'].iloc[0])
            else:
                cat_match = self.consumption_df[self.consumption_df['product_id'] == product_id]
                product_category = int(cat_match['product_category'].iloc[0]) if len(cat_match) > 0 else 0
            
            actual_qty = actual_quantities_2025.get(product_id, 0)
            actual_amount = actual_amounts_2025.get(product_id, 0)
            
            forecast_qty = forecast_quantities_2026.get(product_id, 0)
            
            avg_price = avg_prices.get(product_id, 0)
            
            forecast_amount = forecast_qty * avg_price if avg_price > 0 else 0
            
            safety_stock = self.calculate_safety_stock(product_id, forecast_qty)
            rop = self.calculate_rop(product_id, forecast_qty, safety_stock)
            
            optimal_order_qty = self.calculate_optimal_order_qty(product_id, forecast_qty)
            
            pattern = self.calculate_monthly_pattern(product_id)
            monthly_forecast = [int(round(forecast_qty * p)) for p in pattern]
            
            total = sum(monthly_forecast)
            if total != forecast_qty and total > 0:
                diff = forecast_qty - total
                max_idx = np.argmax(monthly_forecast)
                monthly_forecast[max_idx] += diff
            
            result = {
                'group': 3,
                'product_id': product_id,
                'product_category': product_category,
                'actual_2025_qty': actual_qty,
                'actual_2025_amount': round(actual_amount, 2),
                'forecast_2026_qty': forecast_qty,
                'forecast_2026_amount': round(forecast_amount, 2),
                'change_qty_percent': round(((forecast_qty / actual_qty - 1) * 100) if actual_qty > 0 else 0, 1),
                'change_amount_percent': round(((forecast_amount / actual_amount - 1) * 100) if actual_amount > 0 else 0, 1),
                'avg_price': round(avg_price, 2),
                'safety_stock': safety_stock,
                'rop': rop,
                'optimal_order_qty': optimal_order_qty
            }
            
            for i, qty in enumerate(monthly_forecast, 1):
                result[f'month_{i}_qty'] = qty
            
            results.append(result)
        
        print(f"Группа 3: обработано {len(results)} товаров")
        return results


class InventoryForecastModelGroup4:
    def __init__(self, orders_df, consumption_df):
        """
        Инициализация модели для группы 4
        """
        self.orders_df = orders_df.copy()
        self.consumption_df = consumption_df.copy()
        self.target_products = [74, 75, 82, 97, 105, 106, 113, 114, 121, 125, 
                                65, 68, 69, 0, 22, 38, 66, 72]
        
    def filter_data(self):
        """
        Фильтрация данных по заданным product_id
        """

        self.orders_df = self.orders_df[self.orders_df['product_id'].isin(self.target_products)]
        self.consumption_df = self.consumption_df[self.consumption_df['product_id'].isin(self.target_products)]
        
        if not pd.api.types.is_datetime64_any_dtype(self.orders_df['order_date']):
            self.orders_df['order_date'] = pd.to_datetime(self.orders_df['order_date'])
        if not pd.api.types.is_datetime64_any_dtype(self.orders_df['delivery_date']):
            self.orders_df['delivery_date'] = pd.to_datetime(self.orders_df['delivery_date'])
        if not pd.api.types.is_datetime64_any_dtype(self.consumption_df['consumption_date']):
            self.consumption_df['consumption_date'] = pd.to_datetime(self.consumption_df['consumption_date'])
        
        if 'year' not in self.orders_df.columns:
            self.orders_df['year'] = self.orders_df['delivery_date'].dt.year
            self.orders_df['month'] = self.orders_df['delivery_date'].dt.month
        
        if 'year' not in self.consumption_df.columns:
            self.consumption_df['year'] = self.consumption_df['consumption_date'].dt.year
            self.consumption_df['month'] = self.consumption_df['consumption_date'].dt.month
        
        print(f"Группа 4: товаров в списке: {len(self.target_products)}")
        return self.target_products
    
    def calculate_actual_2025_data(self):
        """
        Расчет фактических данных за 2025 год (количество и сумма)
        """
        orders_2025 = self.orders_df[self.orders_df['year'] == 2025].copy()
        
        if len(orders_2025) == 0:
            return {}, {}
        
        actual_quantities = {}
        actual_amounts = {}
        
        for product_id in self.target_products:
            product_orders = orders_2025[orders_2025['product_id'] == product_id]
            
            if len(product_orders) > 0:
                total_qty = int(product_orders['valid_delivered_qty'].sum())
                total_amount = product_orders['amount'].sum()
                
                actual_quantities[product_id] = total_qty
                actual_amounts[product_id] = total_amount
            else:
                actual_quantities[product_id] = 0
                actual_amounts[product_id] = 0
        
        return actual_quantities, actual_amounts
    
    def calculate_avg_unit_price(self, product_id):
        """
        Расчет средней цены за единицу товара
        """
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['valid_delivered_qty'] > 0)
        ].copy()
        
        if len(product_orders) == 0:
            return 0
        
        product_orders['price_per_unit'] = product_orders['amount'] / product_orders['valid_delivered_qty']
        
        prices = product_orders['price_per_unit']
        q1 = prices.quantile(0.25)
        q3 = prices.quantile(0.75)
        iqr = q3 - q1
        valid_prices = prices[(prices >= q1 - 1.5*iqr) & (prices <= q3 + 1.5*iqr)]
        
        if len(valid_prices) > 0:
            return valid_prices.mean()
        else:
            return prices.median() if not np.isnan(prices.median()) else 0
    
    def analyze_trend_2025(self, product_id):
        """
        Анализ тренда потребления во второй половине 2025 года
        """
        product_consumption = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ].sort_values('consumption_date')
        
        if len(product_consumption) < 6:
            return 0
        
        mid_point = len(product_consumption) // 2
        first_half = product_consumption.iloc[:mid_point]['qty'].sum()
        second_half = product_consumption.iloc[mid_point:]['qty'].sum()
        
        if first_half > 0:
            return (second_half - first_half) / first_half
        return 0
    
    def calculate_optimal_reduction_factor(self, product_id, actual_qty_2025, trend):
        """
        Расчет оптимального коэффициента снижения для каждого товара
        """
        if actual_qty_2025 == 0:
            return 1.0
        
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['year'] == 2025)
        ]
        
        order_frequency = len(product_orders)
        
        product_consumption = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ]
        
        if len(product_consumption) > 3:
            consumption_std = product_consumption['qty'].std()
            consumption_mean = product_consumption['qty'].mean()
            demand_variation = consumption_std / consumption_mean if consumption_mean > 0 else 0
        else:
            demand_variation = 0.3
        
        if order_frequency > 8:
            reduction = 0.98 
        elif order_frequency > 5:
            reduction = 0.985  
        elif demand_variation < 0.2:
            reduction = 0.97  
        elif demand_variation > 0.5:
            reduction = 0.99  
        else:
            reduction = 0.98  
        
        if trend < -0.15:
            reduction *= 0.99
        elif trend > 0.15:
            reduction *= 1.01
        
        return reduction
    
    def forecast_2026_quantities(self, actual_quantities_2025, actual_amounts_2025, avg_prices):
        """
        Прогноз количества товара на 2026 год с оптимизацией и ограничением 15% по сумме
        """
        forecast_quantities = {}
        
        for product_id in self.target_products:
            actual_qty = actual_quantities_2025.get(product_id, 0)
            actual_amount = actual_amounts_2025.get(product_id, 0)
            avg_price = avg_prices.get(product_id, 0)
            
            if actual_qty == 0 or actual_amount == 0:
                forecast_quantities[product_id] = 0
                continue
            
            trend = self.analyze_trend_2025(product_id)
            
            reduction_factor = self.calculate_optimal_reduction_factor(
                product_id, actual_qty, trend
            )
            
            forecast_qty = int(round(actual_qty * reduction_factor))
            forecast_amount = forecast_qty * avg_price
            
            if actual_amount > 0:
                amount_change_percent = (forecast_amount - actual_amount) / actual_amount * 100
                if abs(amount_change_percent) > 15:
                    if amount_change_percent > 0:
                        target_amount = actual_amount * 1.15
                        forecast_qty = int(round(target_amount / avg_price))
                    else:
                        target_amount = actual_amount * 0.85
                        forecast_qty = int(round(target_amount / avg_price))
            
            min_qty = max(1, int(actual_qty * 0.85))
            forecast_qty = max(min_qty, forecast_qty)
            
            forecast_quantities[product_id] = forecast_qty
        
        return forecast_quantities
    
    def calculate_monthly_pattern(self, product_id):
        """
        Расчет помесячного паттерна распределения на основе 2025 года
        """
        consumption_2025 = self.consumption_df[
            (self.consumption_df['product_id'] == product_id) & 
            (self.consumption_df['year'] == 2025)
        ]
        
        if len(consumption_2025) > 0:
            monthly = consumption_2025.groupby('month')['qty'].sum()
            
            pattern = []
            for month in range(1, 13):
                if month in monthly.index:
                    pattern.append(monthly[month])
                else:
                    pattern.append(0)
            
            total = sum(pattern)
            if total > 0:
                return [p / total for p in pattern]
        
        all_consumption = self.consumption_df[self.consumption_df['product_id'] == product_id]
        if len(all_consumption) > 0:
            monthly = all_consumption.groupby('month')['qty'].sum()
            pattern = []
            for month in range(1, 13):
                if month in monthly.index:
                    pattern.append(monthly[month])
                else:
                    pattern.append(0)
            
            total = sum(pattern)
            if total > 0:
                return [p / total for p in pattern]
        
        return [1/12] * 12
    
    def calculate_lead_time(self, product_id):
        """
        Расчет среднего времени поставки
        """
        product_orders = self.orders_df[
            (self.orders_df['product_id'] == product_id) & 
            (self.orders_df['valid_delivered_qty'] > 0)
        ].copy()
        
        if len(product_orders) == 0:
            return 14
        
        product_orders['lead_time'] = (product_orders['delivery_date'] - product_orders['order_date']).dt.days
        product_orders = product_orders[product_orders['lead_time'] > 0]
        
        if len(product_orders) == 0:
            return 14
        
        return product_orders['lead_time'].mean()
    
    def calculate_safety_stock(self, product_id, forecast_qty):
        """
        Расчет страхового запаса
        """
        if forecast_qty == 0:
            return 0
        
        avg_lead_time = self.calculate_lead_time(product_id)
        
        consumption = self.consumption_df[self.consumption_df['product_id'] == product_id]
        if len(consumption) > 3:
            demand_std = consumption['qty'].std()
            demand_mean = consumption['qty'].mean()
            demand_variation = demand_std / demand_mean if demand_mean > 0 else 0.3
        else:
            demand_variation = 0.3
        
        avg_daily = forecast_qty / 365
        z_score = 1.65
        safety_stock = z_score * avg_daily * np.sqrt(avg_lead_time) * demand_variation
        
        return int(round(max(1, safety_stock)))
    
    def calculate_rop(self, product_id, forecast_qty, safety_stock):
        """
        Расчет точки перезаказа
        """
        if forecast_qty == 0:
            return 0
        
        avg_lead_time = self.calculate_lead_time(product_id)
        avg_daily = forecast_qty / 365
        rop = avg_daily * avg_lead_time + safety_stock
        
        return int(round(max(1, rop)))
    
    def calculate_optimal_order_qty(self, product_id, forecast_qty):
        """
        Расчет оптимального размера заказа
        """
        if forecast_qty == 0:
            return 0
        
        product_orders = self.orders_df[self.orders_df['product_id'] == product_id]
        
        if len(product_orders) > 0:
            median_order = product_orders['valid_delivered_qty'].median()
            
            if not np.isnan(median_order) and median_order > 0:
                if median_order > forecast_qty / 2:
                    return int(round(forecast_qty / 4))
                return int(round(median_order))
        
        return int(round(forecast_qty / 4))
    
    def run_group4(self):
        """
        Запуск расчетов для группы 4
        """
        print("\n" + "="*80)
        print("ГРУППА 4: РАСЧЕТЫ")
        print("="*80)
        
        self.filter_data()
        
        actual_quantities_2025, actual_amounts_2025 = self.calculate_actual_2025_data()
        
        avg_prices = {}
        for product_id in self.target_products:
            avg_prices[product_id] = self.calculate_avg_unit_price(product_id)
        
        forecast_quantities_2026 = self.forecast_2026_quantities(
            actual_quantities_2025, actual_amounts_2025, avg_prices
        )
        
        results = []
        
        for product_id in self.target_products:
            cat_match = self.orders_df[self.orders_df['product_id'] == product_id]
            if len(cat_match) > 0:
                product_category = str(cat_match['product_category'].iloc[0])
            else:
                cat_match = self.consumption_df[self.consumption_df['product_id'] == product_id]
                product_category = str(cat_match['product_category'].iloc[0]) if len(cat_match) > 0 else "Unknown"
            
            actual_qty = actual_quantities_2025.get(product_id, 0)
            actual_amount = actual_amounts_2025.get(product_id, 0)
            
            forecast_qty = forecast_quantities_2026.get(product_id, 0)
            
            avg_price = avg_prices.get(product_id, 0)
            
            forecast_amount = forecast_qty * avg_price if avg_price > 0 else 0
            
            safety_stock = self.calculate_safety_stock(product_id, forecast_qty)
            rop = self.calculate_rop(product_id, forecast_qty, safety_stock)
            
            optimal_order_qty = self.calculate_optimal_order_qty(product_id, forecast_qty)
            
            pattern = self.calculate_monthly_pattern(product_id)
            monthly_forecast = [int(round(forecast_qty * p)) for p in pattern]
            
            total = sum(monthly_forecast)
            if total != forecast_qty and total > 0:
                diff = forecast_qty - total
                max_idx = np.argmax(monthly_forecast)
                monthly_forecast[max_idx] += diff
            
            result = {
                'group': 4,
                'product_id': product_id,
                'product_category': product_category,
                'actual_2025_qty': actual_qty,
                'actual_2025_amount': round(actual_amount, 2),
                'forecast_2026_qty': forecast_qty,
                'forecast_2026_amount': round(forecast_amount, 2),
                'change_qty_percent': round(((forecast_qty / actual_qty - 1) * 100) if actual_qty > 0 else 0, 1),
                'change_amount_percent': round(((forecast_amount / actual_amount - 1) * 100) if actual_amount > 0 else 0, 1),
                'avg_price': round(avg_price, 2),
                'safety_stock': safety_stock,
                'rop': rop,
                'optimal_order_qty': optimal_order_qty
            }
            
            for i, qty in enumerate(monthly_forecast, 1):
                result[f'month_{i}_qty'] = qty
            
            results.append(result)
        
        print(f"Группа 4: обработано {len(results)} товаров")
        return results


def calculate_optimization_analysis(df, key_rate):
    """
    Расчет показателей оптимизации для каждого товара с учетом ключевой ставки
    """
    optimization_data = []
    
    for _, row in df.iterrows():
        product_id = row['product_id']
        group = row['group']
        actual_qty = row['actual_2025_qty']
        forecast_qty = row['forecast_2026_qty']
        actual_amount = row['actual_2025_amount']
        forecast_amount = row['forecast_2026_amount']
        safety_stock = row['safety_stock']
        rop = row['rop']
        optimal_order_qty = row['optimal_order_qty']
        
        avg_daily_2025 = actual_qty / 365 if actual_qty > 0 else 0
        avg_daily_2026 = forecast_qty / 365 if forecast_qty > 0 else 0
        
        if actual_qty > 0:
            reduction_percent = (actual_qty - forecast_qty) / actual_qty * 100
        else:
            reduction_percent = 0
        
        if safety_stock > 0:
            turnover_ratio = forecast_qty / safety_stock if safety_stock > 0 else 0
        else:
            turnover_ratio = 0
        
        if avg_daily_2026 > 0:
            safety_stock_days = safety_stock / avg_daily_2026
        else:
            safety_stock_days = 0
        
        if optimal_order_qty > 0:
            orders_per_year = forecast_qty / optimal_order_qty
        else:
            orders_per_year = 0
        
        avg_inventory_value = safety_stock * row['avg_price'] if row['avg_price'] > 0 else 0
        holding_cost = avg_inventory_value * (key_rate / 100) 
        
        optimization_data.append({
            'group': group,
            'product_id': product_id,
            'actual_qty_2025': actual_qty,
            'forecast_qty_2026': forecast_qty,
            'qty_reduction': actual_qty - forecast_qty,
            'qty_reduction_percent': round(reduction_percent, 1),
            'avg_daily_demand_2026': round(avg_daily_2026, 2),
            'safety_stock': safety_stock,
            'safety_stock_days': round(safety_stock_days, 1),
            'rop': rop,
            'rop_days': round(rop / avg_daily_2026, 1) if avg_daily_2026 > 0 else 0,
            'optimal_order_qty': optimal_order_qty,
            'estimated_orders_per_year': round(orders_per_year, 1),
            'actual_amount_2025': actual_amount,
            'forecast_amount_2026': forecast_amount,
            'amount_savings': actual_amount - forecast_amount,
            'amount_savings_percent': round((actual_amount - forecast_amount) / actual_amount * 100, 1) if actual_amount > 0 else 0,
            'avg_inventory_value': round(avg_inventory_value, 2),
            'holding_cost_at_key_rate': round(holding_cost, 2)
        })
    
    return pd.DataFrame(optimization_data)


def calculate_group_optimization_summary(optimization_df):
    """
    Расчет сводной статистики по группам для анализа оптимизации
    """
    groups = optimization_df['group'].unique()
    summary_data = []
    
    for group in sorted(groups):
        group_data = optimization_df[optimization_df['group'] == group]
        
        total_qty_2025 = group_data['actual_qty_2025'].sum()
        total_qty_2026 = group_data['forecast_qty_2026'].sum()
        total_amount_2025 = group_data['actual_amount_2025'].sum()
        total_amount_2026 = group_data['forecast_amount_2026'].sum()
        
        summary_data.append({
            'Группа': group,
            'Количество товаров': len(group_data),
            'Общее кол-во 2025': f"{total_qty_2025:,.0f}",
            'Общее кол-во 2026': f"{total_qty_2026:,.0f}",
            'Изменение кол-ва (%)': f"{((total_qty_2026/total_qty_2025-1)*100) if total_qty_2025>0 else 0:+.1f}%",
            'Экономия в кол-ве': f"{total_qty_2025 - total_qty_2026:,.0f}",
            'Сумма 2025': f"{total_amount_2025:,.2f}",
            'Сумма 2026': f"{total_amount_2026:,.2f}",
            'Изменение суммы (%)': f"{((total_amount_2026/total_amount_2025-1)*100) if total_amount_2025>0 else 0:+.1f}%",
            'Экономия в деньгах': f"{total_amount_2025 - total_amount_2026:,.2f}",
            'Ср. страховой запас': f"{group_data['safety_stock'].mean():.0f}",
            'Ср. ROP': f"{group_data['rop'].mean():.0f}",
            'Ср. заказов в год': f"{group_data['estimated_orders_per_year'].mean():.1f}"
        })
    
    return pd.DataFrame(summary_data)


def safe_save_to_excel(dfs_dict, base_filename):
    """
    Безопасное сохранение в Excel с несколькими листами
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{base_filename.replace('.xlsx', '')}_{timestamp}.xlsx"
    
    try:
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            for sheet_name, df in dfs_dict.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"Файл сохранен: {filename}")
        return filename
    except PermissionError:
        alt_filename = f"{base_filename.replace('.xlsx', '')}_new_{timestamp}.xlsx"
        try:
            with pd.ExcelWriter(alt_filename, engine='openpyxl') as writer:
                for sheet_name, df in dfs_dict.items():
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"Файл сохранен (альтернативное имя): {alt_filename}")
            return alt_filename
        except Exception as e:
            print(f"Не удалось сохранить Excel: {e}")
            csv_filename = filename.replace('.xlsx', '.csv')
            dfs_dict['Детальный прогноз'].to_csv(csv_filename, index=False, encoding='utf-8-sig')
            print(f"Данные сохранены как CSV: {csv_filename}")
            return csv_filename
    except Exception as e:
        print(f"Ошибка при сохранении: {e}")
        return None


def main():
    """
    Основная функция, объединяющая все четыре группы товаров
    """
    print("="*80)
    print("ОБЪЕДИНЕННАЯ МОДЕЛЬ ПРОГНОЗИРОВАНИЯ ЗАПАСОВ (ВСЕ 4 ГРУППЫ)")
    print("="*80)
    print("Версия: оптимизированная (снижение издержек)")
    print("Максимальное изменение суммы: 15%")
    print("="*80)
    
    try:
        key_rate = float(input("\nВведите значение ключевой ставки ЦБ РФ (в %): ").replace(',', '.'))
        print(f"Принято: ключевая ставка = {key_rate}%")
    except:
        key_rate = 21.0 
        print(f"Ошибка ввода. Используется значение по умолчанию: {key_rate}%")
    
    orders_file = 'final_orders_train.xlsx'
    consumption_file = 'final_consumption_train.xlsx'
    
    if not os.path.exists(orders_file):
        orders_file = input("Введите путь к final_orders_train.xlsx: ")
    
    if not os.path.exists(consumption_file):
        consumption_file = input("Введите путь к final_consumption_train.xlsx: ")
    
    try:
        print("\n" + "="*80)
        print("ЗАГРУЗКА ИСХОДНЫХ ДАННЫХ")
        print("="*80)
        
        orders_df_full = pd.read_excel(orders_file)
        consumption_df_full = pd.read_excel(consumption_file)
        
        orders_df_full['order_date'] = pd.to_datetime(orders_df_full['order_date'])
        orders_df_full['delivery_date'] = pd.to_datetime(orders_df_full['delivery_date'])
        consumption_df_full['consumption_date'] = pd.to_datetime(consumption_df_full['consumption_date'])
        
        orders_df_full['year'] = orders_df_full['delivery_date'].dt.year
        orders_df_full['month'] = orders_df_full['delivery_date'].dt.month
        consumption_df_full['year'] = consumption_df_full['consumption_date'].dt.year
        consumption_df_full['month'] = consumption_df_full['consumption_date'].dt.month
        
        print(f"Всего заказов в исходном файле: {len(orders_df_full)}")
        print(f"Всего потреблений в исходном файле: {len(consumption_df_full)}")
        
        results_group1 = run_group1(orders_df_full, consumption_df_full)
        
        model_group2 = InventoryForecastModelGroup2(orders_df_full, consumption_df_full)
        results_group2 = model_group2.run_group2()
        
        model_group3 = InventoryForecastModelGroup3(orders_df_full, consumption_df_full)
        results_group3 = model_group3.run_group3()
        
        model_group4 = InventoryForecastModelGroup4(orders_df_full, consumption_df_full)
        results_group4 = model_group4.run_group4()
        
        print("\n" + "="*80)
        print("ОБЪЕДИНЕНИЕ РЕЗУЛЬТАТОВ ВСЕХ ГРУПП")
        print("="*80)
        
        all_results = results_group1 + results_group2 + results_group3 + results_group4
        combined_df = pd.DataFrame(all_results)
        
        combined_df = combined_df.sort_values(['group', 'product_id'])
        
        for i in range(1, 13):
            col = f'month_{i}_qty'
            if col not in combined_df.columns:
                combined_df[col] = 0
        
        base_cols = ['group', 'product_id', 'product_category', 
                    'actual_2025_qty', 'actual_2025_amount',
                    'forecast_2026_qty', 'forecast_2026_amount',
                    'change_qty_percent', 'change_amount_percent',
                    'avg_price', 'safety_stock', 'rop', 'optimal_order_qty']
        
        month_cols = [f'month_{i}_qty' for i in range(1, 13)]
        
        final_cols = base_cols + month_cols
        final_df = combined_df[final_cols]
        
        print("\n" + "="*80)
        print("РАСЧЕТ ПОКАЗАТЕЛЕЙ ОПТИМИЗАЦИИ")
        print("="*80)
        print(f"Ключевая ставка: {key_rate}%")
        print(f"Максимальное изменение суммы: 15%")
        
        optimization_df = calculate_optimization_analysis(final_df, key_rate)
        group_optimization_summary = calculate_group_optimization_summary(optimization_df)
        
        total_qty_2025 = final_df['actual_2025_qty'].sum()
        total_qty_2026 = final_df['forecast_2026_qty'].sum()
        total_amount_2025 = final_df['actual_2025_amount'].sum()
        total_amount_2026 = final_df['forecast_2026_amount'].sum()
        
        total_change_qty_percent = (total_qty_2026 / total_qty_2025 - 1) * 100 if total_qty_2025 > 0 else 0
        total_change_amount_percent = (total_amount_2026 / total_amount_2025 - 1) * 100 if total_amount_2025 > 0 else 0
        
        total_products = len(final_df)
        expected_total = 118
        
        print(f"\nОжидаемое количество товаров: {expected_total}")
        print(f"Фактически обработано: {total_products}")
        
        if total_products < expected_total:
            print(f"ВНИМАНИЕ: Не хватает {expected_total - total_products} товаров!")
            
            all_target_products = []
            all_target_products.extend([80, 81, 83, 86, 93, 94, 109, 110, 117, 118, 124, 
                                        101, 102, 85, 1, 24, 26, 32, 37, 46, 47, 50, 67, 
                                        45, 54, 56, 57, 58, 61, 70, 71]) 
            all_target_products.extend([76, 77, 78, 79, 87, 88, 89, 90, 
                                        95, 96, 98, 99, 103, 104, 111, 112, 115, 119, 120, 
                                        122, 126, 127, 6, 21, 25, 30, 31, 42, 43, 48, 63, 
                                        64, 5, 34, 35, 36, 7, 8, 11, 12, 13, 14, 16, 17, 
                                        18, 19, 27, 28, 29, 73])  
            all_target_products.extend([84, 91, 92, 100, 107, 108, 116, 123, 
                                        2, 3, 15, 23, 39, 40, 41, 44, 53])  
            all_target_products.extend([74, 75, 82, 97, 105, 106, 113, 114, 121, 125, 
                                        65, 68, 69, 0, 22, 38, 66, 72]) 
            
            found_products = set(final_df['product_id'].unique())
            missing_products = set(all_target_products) - found_products
            if missing_products:
                print(f"Отсутствуют товары: {sorted(missing_products)}")
        
        dfs_to_save = {
            'Детальный прогноз': final_df,
            'Сводная статистика': pd.DataFrame({
                'Показатель': [
                    'Всего товаров',
                    'Ожидаемое количество товаров',
                    'Максимальное изменение суммы (%)',
                    'Ключевая ставка (%)',
                    'Общее количество 2025 (шт)',
                    'Общее количество 2026 (шт)',
                    'Изменение количества (%)',
                    'Общая сумма 2025 (руб)',
                    'Общая сумма 2026 (руб)',
                    'Изменение суммы (%)',
                    'Экономия в количестве (шт)',
                    'Экономия в деньгах (руб)'
                ],
                'Значение': [
                    total_products,
                    expected_total,
                    15,
                    key_rate,
                    f"{total_qty_2025:,.0f}",
                    f"{total_qty_2026:,.0f}",
                    f"{total_change_qty_percent:+.1f}%",
                    f"{total_amount_2025:,.2f}",
                    f"{total_amount_2026:,.2f}",
                    f"{total_change_amount_percent:+.1f}%",
                    f"{total_qty_2025 - total_qty_2026:,.0f}",
                    f"{total_amount_2025 - total_amount_2026:,.2f}"
                ]
            }),
            'Статистика по группам': pd.DataFrame([
                {
                    'Группа': group,
                    'Количество товаров': len(group_df),
                    'Количество 2025 (шт)': f"{group_df['actual_2025_qty'].sum():,.0f}",
                    'Количество 2026 (шт)': f"{group_df['forecast_2026_qty'].sum():,.0f}",
                    'Изменение количества (%)': f"{((group_df['forecast_2026_qty'].sum()/group_df['actual_2025_qty'].sum()-1)*100) if group_df['actual_2025_qty'].sum()>0 else 0:+.1f}%",
                    'Сумма 2025 (руб)': f"{group_df['actual_2025_amount'].sum():,.2f}",
                    'Сумма 2026 (руб)': f"{group_df['forecast_2026_amount'].sum():,.2f}",
                    'Изменение суммы (%)': f"{((group_df['forecast_2026_amount'].sum()/group_df['actual_2025_amount'].sum()-1)*100) if group_df['actual_2025_amount'].sum()>0 else 0:+.1f}%"
                }
                for group in [1, 2, 3, 4] 
                if len(group_df := final_df[final_df['group'] == group]) > 0
            ]),
            'Анализ оптимизации': optimization_df,
            'Оптимизация по группам': group_optimization_summary,
            'Ключевые метрики': pd.DataFrame([
                {'Метрика': 'Максимальное изменение суммы (%)', 'Значение': 15},
                {'Метрика': 'Ключевая ставка (%)', 'Значение': key_rate},
                {'Метрика': 'Средний страховой запас (шт)', 'Значение': f"{optimization_df['safety_stock'].mean():.0f}"},
                {'Метрика': 'Средняя точка перезаказа ROP (шт)', 'Значение': f"{optimization_df['rop'].mean():.0f}"},
                {'Метрика': 'Средний оптимальный размер заказа (шт)', 'Значение': f"{optimization_df['optimal_order_qty'].mean():.0f}"},
                {'Метрика': 'Среднее количество заказов в год', 'Значение': f"{optimization_df['estimated_orders_per_year'].mean():.1f}"},
                {'Метрика': 'Средний срок страхового запаса (дней)', 'Значение': f"{optimization_df['safety_stock_days'].mean():.1f}"},
                {'Метрика': 'Общая экономия в количестве (шт)', 'Значение': f"{total_qty_2025 - total_qty_2026:,.0f}"},
                {'Метрика': 'Общая экономия в деньгах (руб)', 'Значение': f"{total_amount_2025 - total_amount_2026:,.2f}"},
                {'Метрика': 'Средний процент снижения количества', 'Значение': f"{optimization_df['qty_reduction_percent'].mean():.1f}%"},
                {'Метрика': 'Средний процент экономии средств', 'Значение': f"{optimization_df['amount_savings_percent'].mean():.1f}%"},
                {'Метрика': 'Средняя стоимость хранения (по ключевой ставке)', 'Значение': f"{optimization_df['holding_cost_at_key_rate'].mean():.2f}"}
            ])
        }
        

        output_file = safe_save_to_excel(dfs_to_save, 'план_закупок.xlsx')
    
        print("\n" + "="*80)
        print("ИТОГОВАЯ СТАТИСТИКА ПО ВСЕМ ГРУППАМ")
        print("="*80)
        print(f"ВСЕГО ТОВАРОВ: {total_products} из {expected_total}")
        print(f"КЛЮЧЕВАЯ СТАВКА: {key_rate}%")
        print(f"МАКСИМАЛЬНОЕ ИЗМЕНЕНИЕ СУММЫ: 15%")
        print(f"КОЛИЧЕСТВО 2025: {total_qty_2025:,.0f} шт.")
        print(f"КОЛИЧЕСТВО 2026: {total_qty_2026:,.0f} шт.")
        print(f"ИЗМЕНЕНИЕ КОЛИЧЕСТВА: {total_change_qty_percent:+.1f}%")
        print(f"ЭКОНОМИЯ В КОЛИЧЕСТВЕ: {total_qty_2025 - total_qty_2026:,.0f} шт.")
        print("-" * 40)
        print(f"СУММА 2025: {total_amount_2025:,.2f}")
        print(f"СУММА 2026: {total_amount_2026:,.2f}")
        print(f"ИЗМЕНЕНИЕ СУММЫ: {total_change_amount_percent:+.1f}%")
        print(f"ЭКОНОМИЯ В ДЕНЬГАХ: {total_amount_2025 - total_amount_2026:,.2f}")
        print("="*80)
        
        print("\n" + "="*80)
        print("РЕЗУЛЬТАТЫ ОПТИМИЗАЦИИ")
        print("="*80)
        print(f"Средний страховой запас: {optimization_df['safety_stock'].mean():.0f} шт.")
        print(f"Средняя точка перезаказа: {optimization_df['rop'].mean():.0f} шт.")
        print(f"Средний оптимальный заказ: {optimization_df['optimal_order_qty'].mean():.0f} шт.")
        print(f"Среднее количество заказов в год: {optimization_df['estimated_orders_per_year'].mean():.1f}")
        print(f"Средний срок страхового запаса: {optimization_df['safety_stock_days'].mean():.1f} дней")
        print(f"Средняя стоимость хранения: {optimization_df['holding_cost_at_key_rate'].mean():.2f} руб.")
        print("="*80)
        
        print("\nОбъединенная модель успешно завершила работу!")
        print("\nФайл содержит следующие листы:")
        print("1. Детальный прогноз - все товары с прогнозами")
        print("2. Сводная статистика - общие итоги по всем товарам")
        print("3. Статистика по группам - результаты по каждой группе")
        print("4. Анализ оптимизации - детальный анализ по каждому товару")
        print("5. Оптимизация по группам - сводка по группам")
        print("6. Ключевые метрики - основные показатели оптимизации")
        
    except Exception as e:
        print(f"\n Ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()