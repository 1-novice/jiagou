import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import List
from benchmark.metrics_collector import BenchmarkResult

class ResultVisualizer:
    def __init__(self):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        sns.set_style("whitegrid")

    def create_comparison_chart(self, results: List[BenchmarkResult], output_path: str = None):
        data = []
        for result in results:
            data.append({
                '实验组': result.experiment_name,
                '吞吐量(请求/分钟)': result.throughput,
                '平均响应时间(ms)': result.avg_response_time_ms,
                'GPU利用率(%)': result.gpu_utilization,
                '准确率(%)': result.accuracy,
                '请求丢失率(%)': result.request_loss_rate,
                '超时率(%)': result.timeout_rate,
                '缓存命中率(%)': result.cache_hit_rate
            })
        
        df = pd.DataFrame(data)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        metrics = [
            ('吞吐量(请求/分钟)', 'blue'),
            ('平均响应时间(ms)', 'orange'),
            ('GPU利用率(%)', 'green'),
            ('准确率(%)', 'red'),
            ('请求丢失率(%)', 'purple'),
            ('缓存命中率(%)', 'cyan')
        ]
        
        for i, (metric, color) in enumerate(metrics):
            row = i // 3
            col = i % 3
            ax = axes[row, col]
            sns.barplot(data=df, x='实验组', y=metric, color=color, ax=ax)
            ax.set_title(metric)
            ax.tick_params(axis='x', rotation=45)
            
            for p in ax.patches:
                height = p.get_height()
                ax.text(p.get_x() + p.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Comparison chart saved to {output_path}")
        
        plt.show()
        return df

    def create_improvement_chart(self, results: List[BenchmarkResult], output_path: str = None):
        baseline = results[0]
        
        improvements = []
        for i, result in enumerate(results):
            improvements.append({
                '实验组': result.experiment_name,
                '吞吐量提升(%)': ((result.throughput - baseline.throughput) / baseline.throughput * 100),
                '响应时间降低(%)': ((baseline.avg_response_time_ms - result.avg_response_time_ms) / baseline.avg_response_time_ms * 100),
                'GPU利用率提升(%)': ((result.gpu_utilization - baseline.gpu_utilization) / baseline.gpu_utilization * 100),
                '准确率变化(%)': result.accuracy - baseline.accuracy
            })
        
        df = pd.DataFrame(improvements)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics = ['吞吐量提升(%)', '响应时间降低(%)', 'GPU利用率提升(%)', '准确率变化(%)']
        
        for i, metric in enumerate(metrics):
            row = i // 2
            col = i % 2
            ax = axes[row, col]
            sns.barplot(data=df, x='实验组', y=metric, ax=ax)
            ax.set_title(metric)
            ax.axhline(y=0, color='black', linestyle='--')
            ax.tick_params(axis='x', rotation=45)
            
            for p in ax.patches:
                height = p.get_height()
                ax.text(p.get_x() + p.get_width()/2., height,
                        f'{height:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Improvement chart saved to {output_path}")
        
        plt.show()
        return df

    def generate_report(self, results: List[BenchmarkResult], output_path: str = None):
        report = "# 性能评测报告\n\n"
        report += "## 实验概述\n"
        report += "本报告对比了四种不同优化方案的性能表现。\n\n"
        
        report += "## 实验配置\n"
        report += "- 测试样本数：50个（30个简单任务 + 20个复杂任务）\n"
        report += "- 重复次数：3次取平均\n"
        report += "- 测试环境：本地GPU环境\n\n"
        
        report += "## 性能对比表格\n\n"
        report += "| 实验组 | 吞吐量(请求/分钟) | 平均响应时间(ms) | GPU利用率(%) | 准确率(%) | 请求丢失率(%) | 超时率(%) | 缓存命中率(%) |\n"
        report += "|--------|------------------|------------------|--------------|----------|---------------|-----------|---------------|\n"
        
        for result in results:
            report += f"| {result.experiment_name} | {result.throughput:.1f} | {result.avg_response_time_ms:.1f} | {result.gpu_utilization:.1f} | {result.accuracy:.1f} | {result.request_loss_rate:.1f} | {result.timeout_rate:.1f} | {result.cache_hit_rate:.1f} |\n"
        
        report += "\n## 性能提升分析\n\n"
        baseline = results[0]
        
        for i, result in enumerate(results[1:], start=2):
            throughput_improvement = ((result.throughput - baseline.throughput) / baseline.throughput * 100)
            latency_reduction = ((baseline.avg_response_time_ms - result.avg_response_time_ms) / baseline.avg_response_time_ms * 100)
            gpu_improvement = ((result.gpu_utilization - baseline.gpu_utilization) / baseline.gpu_utilization * 100)
            
            report += f"### 实验组{i} vs 实验组1（基线）\n"
            report += f"- 吞吐量提升: **{throughput_improvement:.1f}%**\n"
            report += f"- 响应时间降低: **{latency_reduction:.1f}%**\n"
            report += f"- GPU利用率提升: **{gpu_improvement:.1f}%**\n\n"
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"Report saved to {output_path}")
        
        return report

result_visualizer = ResultVisualizer()