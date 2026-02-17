;;; model.lisp — GPT architecture (Tiny config)
;;; Depends on autograd.lisp

;;; ===== PRNG =====

(defvar *lcg-state* 42)

(defun lcg-next ()
  (setf *lcg-state*
        (logand (+ (* 1664525 *lcg-state*) 1013904223) #xFFFFFFFF))
  *lcg-state*)

(defun random-uniform ()
  (/ (float (lcg-next) 0.0d0) 4294967296.0d0))

(defun random-gaussian ()
  "Box-Muller transform: two uniform samples to one Gaussian sample."
  (let ((u1 (max (random-uniform) 1.0d-10))
        (u2 (random-uniform)))
    (* (sqrt (* -2.0d0 (log u1)))
       (cos (* 2.0d0 (float pi 0.0d0) u2)))))

(defun weighted-choice (weights)
  "Sample from a probability distribution. Returns an index."
  (let* ((total (reduce #'+ weights :initial-value 0.0d0))
         (threshold (* (random-uniform) total))
         (acc 0.0d0))
    (loop for w in weights
          for i from 0
          do (incf acc w)
          when (>= acc threshold) return i
          finally (return i))))

;;; ===== Hyperparameters =====

(defvar *n-embd* 64)
(defvar *n-layer* 2)
(defvar *n-head* 4)
(defvar *head-dim* (/ *n-embd* *n-head*))
(defvar *block-size* 256)
(defvar *vocab-size* nil)

;;; ===== Weight initialization =====

(defun make-matrix (nout nin)
  (loop repeat nout
        collect (loop repeat nin
                      collect (make-val (* (random-gaussian) 0.02d0)))))

;;; ===== State dictionary =====

(defvar *state-dict* (make-hash-table :test #'equal))
(defvar *params* nil)
(defvar *num-params* 0)

(defun sd (key) (gethash key *state-dict*))

(defun init-model (vocab-size)
  "Allocate all weight matrices. Weight tying: lm_head = wte."
  (setf *vocab-size* vocab-size)
  (clrhash *state-dict*)
  (setf (gethash "wte" *state-dict*) (make-matrix *vocab-size* *n-embd*))
  (setf (gethash "wpe" *state-dict*) (make-matrix *block-size* *n-embd*))
  ;; No lm_head — weight tying with wte
  (loop for i below *n-layer*
        for prefix = (format nil "layer~D." i)
        do (flet ((sd-set (name nout nin)
                    (setf (gethash (concatenate 'string prefix name) *state-dict*)
                          (make-matrix nout nin))))
             (sd-set "attn_wq" *n-embd* *n-embd*)
             (sd-set "attn_wk" *n-embd* *n-embd*)
             (sd-set "attn_wv" *n-embd* *n-embd*)
             (sd-set "attn_wo" *n-embd* *n-embd*)
             (sd-set "mlp_fc1" (* 4 *n-embd*) *n-embd*)
             (sd-set "mlp_fc2" *n-embd* (* 4 *n-embd*))))
  ;; Flatten all parameters into one vector for the optimizer.
  ;; Sorted keys ensure deterministic ordering across save/load.
  (let ((all nil)
        (keys nil))
    (maphash (lambda (k v) (declare (ignore v)) (push k keys)) *state-dict*)
    (setf keys (sort keys #'string<))
    (dolist (k keys)
      (dolist (row (gethash k *state-dict*))
        (dolist (val row)
          (push val all))))
    (setf *params* (coerce (nreverse all) 'simple-vector)))
  (setf *num-params* (length *params*))
  (format t "model initialized: ~D parameters~%" *num-params*))

;;; ===== Architecture functions =====

(defun linear (x w)
  "Matrix-vector multiply: y = Wx."
  (mapcar (lambda (wo) (vsum (mapcar #'vmul wo x))) w))

(defun softmax (logits)
  "Convert logits to probabilities. Subtracts max for numerical stability."
  (let* ((max-val (loop for v in logits maximize (val-data v)))
         (exps (mapcar (lambda (v) (vexp (vadd v (- max-val)))) logits))
         (total (vsum exps)))
    (mapcar (lambda (e) (vdiv e total)) exps)))

(defun rmsnorm (x)
  "Root-mean-square normalization with epsilon 1e-5."
  (let* ((ms (vdiv (vsum (mapcar (lambda (v) (vmul v v)) x)) (length x)))
         (scale (vpow (vadd ms 1.0d-5) -0.5d0)))
    (mapcar (lambda (v) (vmul v scale)) x)))

;;; ===== GPT forward pass =====

(defun gpt (token-id pos-id cache-keys cache-vals)
  "Forward pass: token-id + pos-id -> logits over vocab.
   Uses KV cache for autoregressive generation."
  (let* ((x (mapcar #'vadd
                    (nth token-id (sd "wte"))
                    (nth pos-id (sd "wpe"))))
         (x (rmsnorm x)))
    (dotimes (li *n-layer*)
      (let* ((prefix (format nil "layer~D." li))
             ;; Attention block
             (x-residual x)
             (xn (rmsnorm x))
             (q (linear xn (sd (concatenate 'string prefix "attn_wq"))))
             (k (linear xn (sd (concatenate 'string prefix "attn_wk"))))
             (v (linear xn (sd (concatenate 'string prefix "attn_wv")))))
        ;; KV cache
        (setf (svref cache-keys li) (append (svref cache-keys li) (list k)))
        (setf (svref cache-vals li) (append (svref cache-vals li) (list v)))
        (let* ((cached-k (svref cache-keys li))
               (cached-v (svref cache-vals li))
               ;; Multi-head attention
               (x-attn
                 (loop for h below *n-head*
                       for hs = (* h *head-dim*)
                       for he = (+ hs *head-dim*)
                       nconc
                       (let* ((q-h (subseq q hs he))
                              (k-h (mapcar (lambda (kk) (subseq kk hs he))
                                           cached-k))
                              (v-h (mapcar (lambda (vv) (subseq vv hs he))
                                           cached-v))
                              (scale (/ 1.0d0
                                        (sqrt (float *head-dim* 0.0d0))))
                              (attn-logits
                                (mapcar
                                  (lambda (kt)
                                    (vmul (vsum (mapcar #'vmul q-h kt))
                                          scale))
                                  k-h))
                              (attn-weights (softmax attn-logits))
                              (head-out
                                (reduce
                                  (lambda (acc wv)
                                    (destructuring-bind (wt vt) wv
                                      (mapcar (lambda (vi ai)
                                                (vadd (vmul wt vi) ai))
                                              vt acc)))
                                  (mapcar #'list attn-weights v-h)
                                  :initial-value
                                  (loop repeat *head-dim*
                                        collect (make-val 0.0d0)))))
                         head-out))))
          ;; Output projection + residual
          (setf x (mapcar #'vadd
                          (linear x-attn
                                  (sd (concatenate 'string prefix "attn_wo")))
                          x-residual))
          ;; MLP block
          (let ((x-residual x))
            (setf x (rmsnorm x))
            (setf x (linear x (sd (concatenate 'string prefix "mlp_fc1"))))
            (setf x (mapcar #'vrelu x))
            (setf x (linear x (sd (concatenate 'string prefix "mlp_fc2"))))
            (setf x (mapcar #'vadd x x-residual))))))
    ;; Output projection: weight tying with wte
    (linear x (sd "wte"))))
