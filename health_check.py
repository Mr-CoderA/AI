"""
Health Check and Monitoring System
Monitors system components and reports status
"""

import threading
import time
from typing import Dict, Callable, Optional
from dataclasses import dataclass
from datetime import datetime
import psutil
import logging


@dataclass
class HealthStatus:
    """Health status for a component"""
    component: str
    healthy: bool
    message: str
    last_check: datetime
    response_time_ms: Optional[float] = None


class HealthChecker:
    """System health monitoring"""
    
    def __init__(self, config, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.checks: Dict[str, Callable] = {}
        self.status: Dict[str, HealthStatus] = {}
        self.running = False
        self.thread = None
    
    def register_check(self, name: str, check_func: Callable[[], bool]):
        """Register a health check function"""
        self.checks[name] = check_func
        self.logger.info(f"Registered health check: {name}")
    
    def _run_check(self, name: str, check_func: Callable) -> HealthStatus:
        """Run a single health check"""
        start_time = time.time()
        try:
            result = check_func()
            response_time = (time.time() - start_time) * 1000
            
            return HealthStatus(
                component=name,
                healthy=result,
                message="OK" if result else "Check failed",
                last_check=datetime.now(),
                response_time_ms=response_time
            )
        except Exception as e:
            self.logger.error(f"Health check failed for {name}: {e}")
            return HealthStatus(
                component=name,
                healthy=False,
                message=f"Error: {str(e)}",
                last_check=datetime.now()
            )
    
    def _monitoring_loop(self):
        """Background monitoring loop"""
        while self.running:
            try:
                # NEW: Create a copy of checks dict to avoid iteration issues
                checks_snapshot = list(self.checks.items())
                
                for name, check_func in checks_snapshot:
                    status = self._run_check(name, check_func)
                    self.status[name] = status
                    
                    if not status.healthy:
                        self.logger.warning(
                            f"Health check FAILED: {name} - {status.message}"
                        )
                
                # Log system metrics
                self._log_system_metrics()
                
                time.sleep(self.config.HEALTH_CHECK_INTERVAL)
                
            except Exception as e:
                self.logger.error(f"Monitoring loop error: {e}")
                time.sleep(5)
    
    def _log_system_metrics(self):
        """Log system resource usage"""
        try:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            
            self.logger.debug(
                f"System metrics - CPU: {cpu_percent:.1f}%, "
                f"Memory: {memory.percent:.1f}% ({memory.used/1e9:.1f}GB used)"
            )
            
            # Check for resource issues
            if cpu_percent > 90:
                self.logger.warning(f"High CPU usage: {cpu_percent:.1f}%")
            
            if memory.percent > 85:
                self.logger.warning(f"High memory usage: {memory.percent:.1f}%")
                
        except Exception as e:
            self.logger.debug(f"Could not get system metrics: {e}")
    
    def start(self):
        """Start health monitoring"""
        if not self.config.HEALTH_CHECK_ENABLED:
            self.logger.info("Health checks disabled in config")
            return
        
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._monitoring_loop, daemon=True)
            self.thread.start()
            self.logger.info("Health monitoring started")
    
    def stop(self):
        """Stop health monitoring"""
        if self.running:
            self.running = False
            if self.thread:
                self.thread.join(timeout=2)
            self.logger.info("Health monitoring stopped")
    
    def get_status(self) -> Dict[str, HealthStatus]:
        """Get current health status"""
        return self.status.copy()
    
    def is_healthy(self) -> bool:
        """Check if all components are healthy"""
        return all(status.healthy for status in self.status.values())
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()