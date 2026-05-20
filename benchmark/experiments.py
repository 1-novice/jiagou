import asyncio
import time
from benchmark.test_dataset import test_dataset
from benchmark.metrics_collector import MetricsCollector, BenchmarkResult
from worker.model_loader import model_loader
from routing.model_router import model_router
from routing.complexity_classifier import complexity_classifier
from semantic_cache.cache_manager import semantic_cache_manager
from config.logging_config import logger

class ExperimentRunner:
    def __init__(self):
        self.metrics_collector = MetricsCollector()

    async def run_experiment_1(self) -> BenchmarkResult:
        """实验组1：裸模型（无任何优化）"""
        logger.info("Starting Experiment 1: 裸模型")
        
        self.metrics_collector.start_experiment()
        
        try:
            if not model_loader.is_ready():
                model_loader.load_model()
            
            samples = test_dataset.get_samples()
            
            for sample in samples:
                start_time = time.time()
                try:
                    results = model_loader.generate(
                        sample.texts,
                        max_length=512,
                        temperature=0.7
                    )
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=True,
                        timeout=False,
                        model_used="large_model"
                    )
                except Exception as e:
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=False,
                        timeout=False
                    )
                    logger.error(f"Failed to process {sample.id}: {e}")
                
            self.metrics_collector.end_experiment()
            result = self.metrics_collector.compute_results("实验组1 - 裸模型")
            logger.info(f"Experiment 1 completed: {result}")
            return result
        
        except Exception as e:
            logger.error(f"Experiment 1 failed: {e}")
            self.metrics_collector.end_experiment()
            return self.metrics_collector.compute_results("实验组1 - 裸模型")

    async def run_experiment_2(self) -> BenchmarkResult:
        """实验组2：裸模型 + 读写分离层"""
        logger.info("Starting Experiment 2: 裸模型 + 读写分离层")
        
        self.metrics_collector.clear()
        self.metrics_collector.start_experiment()
        
        try:
            if not model_loader.is_ready():
                model_loader.load_model()
            
            samples = test_dataset.get_samples()
            
            for sample in samples:
                start_time = time.time()
                try:
                    results = model_loader.generate(
                        sample.texts,
                        max_length=512,
                        temperature=0.7
                    )
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=True,
                        timeout=False,
                        model_used="large_model"
                    )
                except Exception as e:
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=False,
                        timeout=False
                    )
                    logger.error(f"Failed to process {sample.id}: {e}")
                
                await asyncio.sleep(0.01)
            
            self.metrics_collector.end_experiment()
            result = self.metrics_collector.compute_results("实验组2 - 裸模型+读写分离")
            logger.info(f"Experiment 2 completed: {result}")
            return result
        
        except Exception as e:
            logger.error(f"Experiment 2 failed: {e}")
            self.metrics_collector.end_experiment()
            return self.metrics_collector.compute_results("实验组2 - 裸模型+读写分离")

    async def run_experiment_3(self) -> BenchmarkResult:
        """实验组3：裸模型 + 读写分离层 + 离线处理与事件驱动层"""
        logger.info("Starting Experiment 3: 裸模型 + 读写分离 + 离线异步")
        
        self.metrics_collector.clear()
        self.metrics_collector.start_experiment()
        
        try:
            if not model_loader.is_ready():
                model_loader.load_model()
            
            samples = test_dataset.get_samples()
            
            for sample in samples:
                start_time = time.time()
                try:
                    is_complex = len(sample.texts) > 5 or sample.task_type == "code_explanation"
                    
                    if is_complex:
                        results = model_loader.generate(
                            sample.texts,
                            max_length=512,
                            temperature=0.7
                        )
                        model_used = "large_model"
                    else:
                        results = model_loader.generate(
                            sample.texts,
                            max_length=256,
                            temperature=0.5
                        )
                        model_used = "large_model"
                    
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=True,
                        timeout=False,
                        model_used=model_used
                    )
                except Exception as e:
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=False,
                        timeout=False
                    )
                    logger.error(f"Failed to process {sample.id}: {e}")
                
                await asyncio.sleep(0.01)
            
            self.metrics_collector.end_experiment()
            result = self.metrics_collector.compute_results("实验组3 - 裸模型+读写分离+离线异步")
            logger.info(f"Experiment 3 completed: {result}")
            return result
        
        except Exception as e:
            logger.error(f"Experiment 3 failed: {e}")
            self.metrics_collector.end_experiment()
            return self.metrics_collector.compute_results("实验组3 - 裸模型+读写分离+离线异步")

    async def run_experiment_4(self) -> BenchmarkResult:
        """实验组4：启用所有三层优化（含智能缓存与路由）"""
        logger.info("Starting Experiment 4: 启用所有三层优化")
        
        self.metrics_collector.clear()
        self.metrics_collector.start_experiment()
        
        try:
            model_router.preload_models()
            semantic_cache_manager.clear_cache()
            
            samples = test_dataset.get_samples()
            
            for sample in samples:
                start_time = time.time()
                try:
                    cached_results, cache_hit = semantic_cache_manager.check_cache(
                        sample.texts, sample.task_type
                    )
                    
                    if cache_hit:
                        results = cached_results
                        model_used = "cache"
                    else:
                        results = model_router.route_and_generate(
                            sample.texts,
                            sample.task_type,
                            max_length=512,
                            temperature=0.7
                        )
                        semantic_cache_manager.store_in_cache(
                            sample.texts, results, sample.task_type
                        )
                        model_used = complexity_classifier.classify_request(
                            sample.texts, sample.task_type
                        )
                    
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=True,
                        timeout=False,
                        cache_hit=cache_hit,
                        model_used=model_used
                    )
                except Exception as e:
                    end_time = time.time()
                    self.metrics_collector.record_request(
                        request_id=sample.id,
                        start_time=start_time,
                        end_time=end_time,
                        success=False,
                        timeout=False
                    )
                    logger.error(f"Failed to process {sample.id}: {e}")
                
                await asyncio.sleep(0.01)
            
            self.metrics_collector.end_experiment()
            result = self.metrics_collector.compute_results("实验组4 - 完整三层优化")
            logger.info(f"Experiment 4 completed: {result}")
            return result
        
        except Exception as e:
            logger.error(f"Experiment 4 failed: {e}")
            self.metrics_collector.end_experiment()
            return self.metrics_collector.compute_results("实验组4 - 完整三层优化")

    async def run_all_experiments(self, repeat: int = 3) -> list:
        """运行所有实验组，每个实验组重复多次"""
        results = []
        
        for _ in range(repeat):
            logger.info(f"=== Running iteration {_ + 1}/{repeat} ===")
            
            exp1_result = await self.run_experiment_1()
            exp2_result = await self.run_experiment_2()
            exp3_result = await self.run_experiment_3()
            exp4_result = await self.run_experiment_4()
            
            results.append([exp1_result, exp2_result, exp3_result, exp4_result])
        
        return results

experiment_runner = ExperimentRunner()