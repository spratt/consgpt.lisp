;;; autograd.lisp — Scalar computation graph with automatic differentiation
;;; Adapted from microgpt.lisp (Karpathy's micrograd in Common Lisp)

;;; Each Value node stores:
;;;   data:        scalar value from the forward pass
;;;   grad:        d(loss)/d(this node), filled during backward
;;;   children:    input nodes that produced this node
;;;   local-grads: d(this node)/d(each child), the chain rule factors

(defstruct (val (:constructor %make-val))
  (data 0.0d0 :type double-float)
  (grad 0.0d0 :type double-float)
  (children nil :type list)
  (local-grads nil :type list))

(defun make-val (x)
  "Leaf node: a plain number with no children."
  (%make-val :data (float x 0.0d0)))

(defun ensure-val (x)
  "Wrap plain numbers so arithmetic accepts mixed arguments."
  (if (val-p x) x (make-val x)))

;;; ===== Differentiable operations =====

(defun vadd (a b)
  "Addition: d(a+b)/da = 1, d(a+b)/db = 1."
  (let ((a (ensure-val a)) (b (ensure-val b)))
    (%make-val :data (+ (val-data a) (val-data b))
               :children (list a b)
               :local-grads (list 1.0d0 1.0d0))))

(defun vmul (a b)
  "Multiplication: d(a*b)/da = b, d(a*b)/db = a."
  (let ((a (ensure-val a)) (b (ensure-val b)))
    (%make-val :data (* (val-data a) (val-data b))
               :children (list a b)
               :local-grads (list (val-data b) (val-data a)))))

(defun vpow (v n)
  "Power: d(x^n)/dx = n * x^(n-1). Exponent n is a plain number."
  (let ((n (float n 0.0d0)))
    (%make-val :data (expt (val-data v) n)
               :children (list v)
               :local-grads (list (* n (expt (val-data v) (1- n)))))))

(defun vlog (v)
  "Natural log: d(ln x)/dx = 1/x."
  (%make-val :data (log (val-data v))
             :children (list v)
             :local-grads (list (/ 1.0d0 (val-data v)))))

(defun vexp (v)
  "Exponential: d(e^x)/dx = e^x."
  (let ((ev (exp (val-data v))))
    (%make-val :data ev
               :children (list v)
               :local-grads (list ev))))

(defun vrelu (v)
  "ReLU: max(0, x). d(relu x)/dx = 1 if x > 0, else 0."
  (let ((d (val-data v)))
    (%make-val :data (max 0.0d0 d)
               :children (list v)
               :local-grads (list (if (plusp d) 1.0d0 0.0d0)))))

;;; ===== Derived operations =====

(defun vneg (v) (vmul v -1.0d0))
(defun vdiv (a b) (vmul a (vpow (ensure-val b) -1.0d0)))
(defun vsum (vs) (reduce #'vadd vs :initial-value (make-val 0.0d0)))

;;; ===== Backward pass =====

(defun backward (loss)
  "Compute d(loss)/d(node) for every node in the graph.
   DFS topological sort, then reverse walk accumulating gradients."
  (let ((topo nil)
        (visited (make-hash-table :test #'eq)))
    (labels ((build-topo (v)
               (unless (gethash v visited)
                 (setf (gethash v visited) t)
                 (dolist (child (val-children v))
                   (build-topo child))
                 (push v topo))))
      (build-topo loss))
    (setf (val-grad loss) 1.0d0)
    (dolist (v topo)
      (let ((g (val-grad v)))
        (loop for child in (val-children v)
              for lg in (val-local-grads v)
              do (incf (val-grad child) (* lg g)))))
    ;; Detach the graph: break all inter-node references so GC can
    ;; collect intermediate nodes individually instead of tracing
    ;; the entire DAG as one connected component.
    (dolist (v topo)
      (setf (val-children v) nil)
      (setf (val-local-grads v) nil))))
