/* SPDX-License-Identifier: GPL-3.0-or-later */
/* A small persistent worker pool for fork-join loops (Pan Diff Blobs, motion_pc.h). run(n, fn) calls fn(task, worker)
 * for task 0 .. n - 1 on the calling thread and the pool's workers; worker is 0 for the caller and 1 .. threads - 1
 * for the others, so a task can use a per-worker scratch buffer. Tasks are handed out dynamically, so which worker
 * runs a task is not fixed: a task must write only its own output and must not depend on the worker. An exception
 * thrown by a task is rethrown by run() after every task has finished. std::thread only, no OpenMP. */
#pragma once
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace sharp_par {

class Pool {
  public:
    explicit Pool(int threads) : n_(threads < 1 ? 1 : threads)
    {
        try {
            for (int i = 1; i < n_; i++) workers_.emplace_back(&Pool::loop, this, i);
        } catch (...) { // no more threads available: carry on with those that started
        }
        n_ = (int)workers_.size() + 1;
    }
    Pool(const Pool &) = delete;
    Pool &operator=(const Pool &) = delete;
    ~Pool()
    {
        {
            std::lock_guard<std::mutex> lk(m_);
            quit_ = true;
        }
        cv_.notify_all();
        for (std::thread &t : workers_) t.join();
    }

    int threads() const { return n_; }

    void run(int ntasks, const std::function<void(int, int)> &fn)
    {
        if (ntasks <= 0) return;
        if (n_ == 1 || ntasks == 1) {
            for (int i = 0; i < ntasks; i++) fn(i, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = &fn;
            total_ = ntasks;
            next_.store(0);
            active_ = n_ - 1;
            err_ = nullptr;
            gen_++;
        }
        cv_.notify_all();
        work(0);
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return active_ == 0; });
        fn_ = nullptr;
        if (err_) std::rethrow_exception(err_);
    }

  private:
    void work(int worker)
    {
        for (;;) {
            const int t = next_.fetch_add(1);
            if (t >= total_) break;
            try {
                (*fn_)(t, worker);
            } catch (...) {
                std::lock_guard<std::mutex> lk(m_);
                if (!err_) err_ = std::current_exception();
                next_.store(total_); // stop handing out tasks
            }
        }
    }
    void loop(int worker)
    {
        unsigned seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return quit_ || gen_ != seen; });
                if (quit_) return;
                seen = gen_;
            }
            work(worker);
            {
                std::lock_guard<std::mutex> lk(m_);
                active_--;
            }
            done_.notify_one();
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int, int)> *fn_ = nullptr;
    int total_ = 0, active_ = 0;
    std::atomic<int> next_{0};
    unsigned gen_ = 0;
    bool quit_ = false;
    std::exception_ptr err_;
};

} // namespace sharp_par
