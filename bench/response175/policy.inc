        # Infer a continuous budget from aggregate attention statistics. No
        # token-string checks or per-question parameters are needed.
        readiness = demand(kv, queries, self.params["demand"])
        weight = min(1.0, max(0.0, (readiness - 0.45) / 0.27))
        n = ids.numel()
        budget = self.reserve + (96 - self.reserve) * weight
