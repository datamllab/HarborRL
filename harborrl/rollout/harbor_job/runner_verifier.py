"""Timing adapter for the pinned Harbor 0.23 single-step shared verifier."""
from contextlib import ExitStack

from harbor.verifier.verifier import Verifier
from harborrl.profiling import Span


class _VerifierEnvironment:
    def __init__(self, environment, phases):
        self.environment = environment
        self.phases = phases

    def __getattr__(self, name):
        return getattr(self.environment, name)

    async def exec(self, *args, **kwargs):
        # In Harbor 0.23 only the test invocation supplies env (even when None).
        # The preceding chmod is preparation. All arguments reach the real env.
        if 'env' not in kwargs:
            return await self.environment.exec(*args, **kwargs)
        self.phases.close()
        with Span('harbor.verifier.test_execution'):
            result = await self.environment.exec(*args, **kwargs)
        self.phases.enter_context(Span('harbor.verifier.result_collection'))
        return result


class ObservedVerifier(Verifier):
    async def verify(self):
        environment = self.environment
        with ExitStack() as phases:
            phases.enter_context(Span('harbor.verifier.prepare'))
            self.environment = _VerifierEnvironment(environment, phases)
            try:
                return await super().verify()
            finally:
                self.environment = environment
