"""Linux rank high-water RSS and, when exposed, sampled Slurm step RAM on each node."""
from pathlib import Path
import resource
import threading


def step_memory_file():
    try:
        entries=Path('/proc/self/cgroup').read_text().splitlines()
    except OSError:return None
    for line in entries:
        _,controllers,path=line.split(':',2)
        if controllers and 'memory' not in controllers.split(','):continue
        root=Path('/sys/fs/cgroup/memory' if controllers else '/sys/fs/cgroup')
        leaf=root/path.lstrip('/')
        for parent in (leaf,*leaf.parents):
            if parent.name.startswith(('step_','step-')):
                file=parent/('memory.usage_in_bytes' if controllers else 'memory.current')
                if file.is_file():return file
    return None


class SubsetMemory:
    def __init__(self,node_leader):
        self.file=step_memory_file() if node_leader else None
        self.stop_event=threading.Event()
        self.max_rank=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024

    def sample(self):
        try:value=int(self.file.read_text())
        except (OSError,ValueError):return
        self.node=max(self.node or 0,value)

    def watch(self):
        while not self.stop_event.wait(0.1):self.sample()

    def begin(self):
        self.max_rank=max(self.max_rank,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        try:
            Path('/proc/self/clear_refs').write_text('5')
            self.reset=True
        except OSError:self.reset=False
        self.node=None
        if self.file:
            self.sample()
            self.stop_event.clear()
            self.thread=threading.Thread(target=self.watch,daemon=True)
            self.thread.start()

    def end(self):
        high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        self.max_rank=max(self.max_rank,high)
        if self.file:
            self.stop_event.set()
            self.thread.join()
            self.sample()
        return dict(rankRssHighWaterBytes=high,rssScope='subset' if self.reset else 'process lifetime through subset',
                    sampledNodeStepPeakBytes=self.node)
