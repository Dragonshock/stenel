;;; emacs-speech-buffer.el --- Unified live current-buffer rendering & tracking -*- lexical-binding: t; -*-

;;; Commentary:
;; Unified host buffer rendering engine depending solely on `emacs-speech-merge'
;; and Emacs 31 built-in primitives (strict unidirectional DAG).
;; Supports both `meeting' and `voice' modes in the user's current writable
;; buffer with zero timestamps, zero default bindings, and zero side buffers:
;; - Lock target buffer object, insert-marker (t), zero-width
;;   preview-overlay (nil, nil, no evaporate), and undo-disabled scratch buffer.
;; - Guard read-only/special/minibuffer startup and gracefully skip runtime
;;   read-only writes with immediate overlay cleanup.
;; - Mirror visual newlines in zero-undo interim previews.
;; - Auto-newline on `utterance_final' without ghost blank lines; keep
;;   `seg-ov' strictly over body text [text-beg, text-end) without trailing "\n".
;; - Keep `org-mode' folded subtrees unexpanded (dual-sided fold detection,
;;   left-edge advance, right-edge & interior `org-fold-region' resealing).
;; - `meeting' mode (`:enable-context-snapshot t'): tracks latest 5 finalized
;;   context entries and pushes debounced `context_snapshot' after manual edits.
;; - `voice' mode (`:max-live-segments 32', `:enable-drop t'): bounded FIFO
;;   eviction of oldest `finalized' `seg-ov' (never evicting `conflict'),
;;   watermark `drop=true' clean removal (preserving user-edited text), and
;;   progressive two-step updates (`rev=101' -> `rev=102').
;; - Perform Path A clean writeback via `save-restriction'+`widen', paired
;;   `undo-boundary' + `with-undo-amalgamate' + `combine-change-calls' +
;;   C-level `replace-region-contents', and preview-overlay realignment.
;; - Delegate user-edited conflicted corrections (Path B) to `emacs-speech-merge'.

;;; Code:

(require 'cl-lib)
(require 'subr-x)
(require 'emacs-speech-merge)

(declare-function org-fold-folded-p "org-fold" (&optional pos spec-or-alias))
(declare-function org-fold-region "org-fold" (from to flag &optional spec-or-alias))

;;; Faces & Tuning Constants

(defface emacs-speech-preview-face
  '((t :inherit shadow :slant italic))
  "Face for volatile interim preview overlay `after-string'."
  :group 'emacs-speech)

(defvar emacs-speech-buffer--max-live-segments 32
  "Default maximum number of pending `finalized' segment overlays in `voice' mode.
When exceeded during long sessions, the oldest `finalized' segment overlay is
released in FIFO order while keeping its text intact.
`conflict' segments owned by `emacs-speech-merge' are never evicted.")

(defvar emacs-speech-buffer--last-unfocused-redisplay 0.0
  "Timestamp (`float-time') of last throttled unfocused `interim' redisplay.")

(defconst emacs-speech-buffer--unfocused-interim-interval 0.1
  "Minimum seconds (100 ms) between unfocused `interim' redisplays.")

;;; Data Structures

(cl-defstruct (emacs-speech--segment (:constructor emacs-speech--make-segment))
  id            ; string: "seg-000042"
  revision      ; integer: last applied revision (100, 101, or 102)
  overlay       ; overlay: strictly [text-beg, text-end), front-advance=t, rear-advance=nil, evaporate=t
  snapshot-text ; string: pure body snapshot without trailing "\n"
  state)        ; symbol: 'finalized | 'conflict

(cl-defstruct (emacs-speech--session (:constructor emacs-speech--make-session))
  session-id              ; string
  mode                    ; symbol: 'meeting | 'voice
  target-buffer           ; buffer object (never buffer-name string)
  insert-marker           ; marker: (copy-marker pos t), positioned after trailing "\n"
  preview-overlay         ; overlay: (make-overlay pos pos buf nil nil), NO evaporate, priority '(nil . 10)
  scratch-buffer          ; buffer: " *emacs-speech-replace-src*" (undo disabled)
  last-finalized-seg-seq  ; integer: monotonic max finalized seg_seq (starts at 0)
  segments                ; hash-table (:test 'equal): pending segments (will_correct=t)
  enable-context-snapshot ; boolean: t for meeting, nil for voice
  enable-drop             ; boolean: t for voice, nil for meeting
  max-live-segments       ; integer or nil: FIFO cap for finalized segments
  seg-order               ; cons (HEAD . TAIL): FIFO queue of finalized segment IDs
  seg-order-len           ; integer: current node count of `seg-order' for bounded compaction
  recent-history          ; list of up to 5 recent context records: (seg-id origin ov-or-nil text)
  context-debounce-timer  ; timer or nil for debounced manual-edit context snapshots
  on-status-change        ; function (): refreshes mode-line
  on-context-snapshot     ; function (entries-vec): sends context_snapshot
  on-buffer-killed)       ; function (): handles target buffer kill

(defvar-local emacs-speech-buffer--active-session nil
  "Active `emacs-speech--session' locked onto this buffer, or nil.")

;;; Helpers

(defsubst emacs-speech-buffer--json-true-p (val)
  "Return non-nil when JSON decoded VAL represents boolean true."
  (and val (not (eq val :false))))

(defun emacs-speech-buffer--parse-seg-seq (seg-id)
  "Extract integer sequence number from SEG-ID such as \"seg-000042\".
Returns 0 for \"pre_session\" or IDs without trailing digits."
  (if (and (stringp seg-id)
           (not (equal seg-id "pre_session"))
           (string-match "\\([0-9]+\\)\\'" seg-id))
      (string-to-number (match-string 1 seg-id))
    0))

(defun emacs-speech-buffer--need-leading-nl-p ()
  "Return non-nil if inserting a new line at point requires a leading newline.
True when not at beginning of line and either not at end of line
or text between line start and point contains non-whitespace."
  (and (not (bolp))
       (or (not (eolp))
           (string-match-p "[^ \t]"
                           (buffer-substring-no-properties
                            (line-beginning-position) (point))))))

(defun emacs-speech-buffer--org-pos-folded-p (pos)
  "Return non-nil if POS lies inside or on either boundary of an Org fold.
Matches left boundary (folded heading newline), fold interior, and
right boundary (end of folded subtree where pos is unfolded but
pos-1 is folded)."
  (and (derived-mode-p 'org-mode)
       (fboundp 'org-fold-folded-p)
       (or (org-fold-folded-p pos)
           (and (> pos (point-min))
                (org-fold-folded-p (1- pos))))))

(defun emacs-speech-buffer-anchor-folded-p (session)
  "Return non-nil if SESSION's insert anchor is in a folded Org subtree."
  (when session
    (let ((buf (emacs-speech--session-target-buffer session))
          (mk (emacs-speech--session-insert-marker session)))
      (when (and (buffer-live-p buf) (marker-buffer mk))
        (with-current-buffer buf
          (save-restriction
            (widen)
            (emacs-speech-buffer--org-pos-folded-p (marker-position mk))))))))

(defun emacs-speech-buffer-anchor-narrowed-p (session)
  "Return non-nil if SESSION's insert anchor lies outside current narrowing."
  (when session
    (let ((buf (emacs-speech--session-target-buffer session))
          (mk (emacs-speech--session-insert-marker session)))
      (when (and (buffer-live-p buf) (marker-buffer mk))
        (with-current-buffer buf
          (let ((pos (marker-position mk)))
            (not (<= (point-min) pos (point-max)))))))))

(defun emacs-speech-buffer--notify-status (session)
  "Invoke SESSION's status-change callback if present."
  (let ((fn (and session (emacs-speech--session-on-status-change session))))
    (when fn
      (funcall fn))))

(defun emacs-speech-buffer--maybe-redisplay-unfocused (buf &optional throttle-p)
  "Refresh visible windows of BUF when the Emacs frame does not hold focus.
When THROTTLE-P is non-nil (for high-frequency `interim' updates), throttle
explicit `redisplay' calls to at most once per 100 ms."
  (when (and (not noninteractive)
             (buffer-live-p buf)
             (fboundp 'frame-focus-state)
             (not (frame-focus-state))
             (get-buffer-window-list buf 'no-minibuf t))
    (if (not throttle-p)
        (redisplay)
      (let ((now (float-time)))
        (when (>= (- now emacs-speech-buffer--last-unfocused-redisplay)
                  emacs-speech-buffer--unfocused-interim-interval)
          (setq emacs-speech-buffer--last-unfocused-redisplay now)
          (redisplay))))))

(defun emacs-speech-buffer--realign-preview-overlay (session)
  "Realign SESSION's zero-width (nil, nil) `preview-overlay' to `insert-marker'."
  (let ((buf (emacs-speech--session-target-buffer session))
        (prev-ov (emacs-speech--session-preview-overlay session))
        (mk (emacs-speech--session-insert-marker session)))
    (when (and (buffer-live-p buf)
               prev-ov (overlay-buffer prev-ov)
               mk (eq (marker-buffer mk) buf))
      (let ((mk-pos (marker-position mk)))
        (when (or (/= (overlay-start prev-ov) mk-pos)
                  (/= (overlay-end prev-ov) mk-pos))
          (move-overlay prev-ov mk-pos mk-pos buf))))))

;;; Context Snapshot Extraction (`meeting' mode)

(defun emacs-speech-buffer--extract-pre-session-lines (buf anchor)
  "Extract up to 5 non-empty lines preceding ANCHOR in BUF.
Returns a chronological list of (\"pre_session\" \"user\" nil TEXT)."
  (with-current-buffer buf
    (save-excursion
      (save-restriction
        (widen)
        (goto-char anchor)
        (let ((lines nil)
              (count 0)
              (cur-line-beg (line-beginning-position)))
          (when (< cur-line-beg anchor)
            (let ((part (string-trim (buffer-substring-no-properties cur-line-beg anchor))))
              (unless (string-empty-p part)
                (push (list "pre_session" "user" nil part) lines)
                (setq count (1+ count)))))
          (goto-char cur-line-beg)
          (while (and (< count 5) (not (bobp)))
            (forward-line -1)
            (let ((txt (string-trim
                        (buffer-substring-no-properties
                         (line-beginning-position) (line-end-position)))))
              (unless (string-empty-p txt)
                (push (list "pre_session" "user" nil txt) lines)
                (setq count (1+ count)))))
          lines)))))

(defun emacs-speech-buffer-extract-initial-context (session)
  "Return a vector of `initial_context' plists for SESSION's `start_session'."
  (let ((entries nil))
    (dolist (rec (emacs-speech--session-recent-history session))
      (let ((txt (nth 3 rec)))
        (unless (string-empty-p txt)
          (push (list :segment_id (nth 0 rec)
                      :origin (nth 1 rec)
                      :text txt)
                entries))))
    (vconcat (nreverse entries))))

(defun emacs-speech-buffer--record-history (session seg-id origin ov text)
  "Record SEG-ID in SESSION's recent-history in ascending `seg_seq' order.
Maintains at most the latest 5 entries (with \"pre_session\" ordered at 0).
Ignores late entries whose `seg_seq' is at or below the lower bound of a
full 5-entry window.  Always trims TEXT before storing."
  (when (emacs-speech--session-enable-context-snapshot session)
    (let* ((trimmed (string-trim (or text "")))
           (hist (emacs-speech--session-recent-history session))
           (existing (and (not (equal seg-id "pre_session"))
                          (cl-find-if (lambda (e) (equal (car e) seg-id)) hist))))
      (if existing
          (progn
            (setcar (nthcdr 1 existing) origin)
            (setcar (nthcdr 2 existing) ov)
            (setcar (nthcdr 3 existing) trimmed)
            t)
        (let* ((seq (emacs-speech-buffer--parse-seg-seq seg-id))
               (len (length hist))
               (min-seq (if hist
                            (emacs-speech-buffer--parse-seg-seq (caar hist))
                          -1)))
          (if (and (>= len 5) (<= seq min-seq))
              nil
            (let ((new-rec (list seg-id origin ov trimmed))
                  (head nil)
                  (tail hist))
              (while (and tail
                          (<= (emacs-speech-buffer--parse-seg-seq (caar tail)) seq))
                (push (car tail) head)
                (setq tail (cdr tail)))
              (setq hist (nconc (nreverse head) (cons new-rec tail)))
              (let ((new-len (length hist)))
                (when (> new-len 5)
                  (setq hist (nthcdr (- new-len 5) hist))))
              (setf (emacs-speech--session-recent-history session) hist)
              t)))))))

(defun emacs-speech-buffer--detach-history-overlay (session seg-id &optional new-text)
  "Clear overlay reference for SEG-ID in SESSION's recent-history.
Distinguishes normal overlay release from user deletion evaporation.
When NEW-TEXT is a string, also updates the cached text (trimmed)."
  (when (emacs-speech--session-enable-context-snapshot session)
    (let ((existing (and (not (equal seg-id "pre_session"))
                         (cl-find-if (lambda (e) (equal (car e) seg-id))
                                     (emacs-speech--session-recent-history session)))))
      (when existing
        (setcar (nthcdr 2 existing) nil)
        (when (stringp new-text)
          (setcar (nthcdr 3 existing) (string-trim new-text)))))))

(defun emacs-speech-buffer-build-context-snapshot (session)
  "Build a vector of up to 5 recent non-empty finalized context plists.
Never includes volatile interim preview text.  Reads live segment overlays
when still attached before anchor, and clears/omits segments whose tracked
overlay evaporated due to full user deletion."
  (let ((buf (emacs-speech--session-target-buffer session))
        (mk (emacs-speech--session-insert-marker session))
        (entries nil))
    (when (and (buffer-live-p buf) (marker-buffer mk))
      (with-current-buffer buf
        (save-restriction
          (widen)
          (let ((anchor (marker-position mk)))
            (dolist (rec (emacs-speech--session-recent-history session))
              (let* ((seg-id (nth 0 rec))
                     (origin (nth 1 rec))
                     (ov (nth 2 rec))
                     (txt (string-trim (or (nth 3 rec) ""))))
                (cond
                 ;; Overlay evaporated (entire segment deleted by user): clear & omit.
                 ((and (overlayp ov) (null (overlay-buffer ov)))
                  (setq txt "")
                  (setcar (nthcdr 2 rec) nil)
                  (setcar (nthcdr 3 rec) ""))
                 ;; Live tracked overlay before anchor: compare trimmed live text.
                 ((and (overlayp ov)
                       (eq (overlay-buffer ov) buf)
                       (<= (overlay-end ov) anchor))
                  (let ((live-txt (string-trim
                                   (buffer-substring-no-properties
                                    (overlay-start ov) (overlay-end ov)))))
                    (unless (equal live-txt txt)
                      (setq txt live-txt
                            origin "user")
                      (setcar (nthcdr 1 rec) origin))
                    (setcar (nthcdr 3 rec) txt)))
                 (t
                  (setcar (nthcdr 3 rec) txt)))
                (unless (string-empty-p txt)
                  (push (list :segment_id seg-id
                              :origin origin
                              :text txt)
                        entries))))))))
    (vconcat (nreverse entries))))

(defun emacs-speech-buffer--send-context-snapshot (session)
  "Send current context snapshot via SESSION's callback if enabled and present."
  (when (emacs-speech--session-enable-context-snapshot session)
    (let ((fn (emacs-speech--session-on-context-snapshot session)))
      (when fn
        (funcall fn (emacs-speech-buffer-build-context-snapshot session))))))

(defun emacs-speech-buffer--schedule-debounced-context (session)
  "Debounce sending `context_snapshot' by 500 ms after manual segment edits."
  (when (emacs-speech--session-enable-context-snapshot session)
    (let ((old-timer (emacs-speech--session-context-debounce-timer session)))
      (when (timerp old-timer)
        (cancel-timer old-timer)))
    (setf (emacs-speech--session-context-debounce-timer session)
          (run-at-time
           0.5 nil
           (lambda (sess)
             (setf (emacs-speech--session-context-debounce-timer sess) nil)
             (when (buffer-live-p (emacs-speech--session-target-buffer sess))
               (emacs-speech-buffer--send-context-snapshot sess)))
           session))))

(defun emacs-speech-buffer--on-segment-modified (ov after _beg _end &optional _len)
  "Mark finalized segment OV as user-edited and schedule debounced context sync."
  (when (and after
             (not emacs-speech--internal-edit-p)
             (overlay-buffer ov))
    (let ((buf (overlay-buffer ov)))
      (with-current-buffer buf
        (let ((sess emacs-speech-buffer--active-session))
          (when (and sess (emacs-speech--session-enable-context-snapshot sess))
            (let* ((seg-id (overlay-get ov 'emacs-speech-segment-id))
                   (entry (and seg-id
                               (cl-find-if
                                (lambda (e) (equal (car e) seg-id))
                                (emacs-speech--session-recent-history sess)))))
              (when entry
                (setcar (nthcdr 1 entry) "user")))
            (emacs-speech-buffer--schedule-debounced-context sess)))))))

;;; Bounded O(1) FIFO Queue & Long-Session Eviction (`voice' mode)

(defun emacs-speech-buffer--order-push (session seg-id)
  "Push SEG-ID onto SESSION's FIFO `seg-order' queue in O(1) time."
  (when (emacs-speech--session-max-live-segments session)
    (let ((queue (emacs-speech--session-seg-order session))
          (cell (list seg-id)))
      (if (cdr queue)
          (setcdr (cdr queue) cell)
        (setcar queue cell))
      (setcdr queue cell)
      (cl-incf (emacs-speech--session-seg-order-len session)))))

(defun emacs-speech-buffer--order-pop (session)
  "Pop and return the head segment ID from SESSION's FIFO queue, or nil."
  (let* ((queue (emacs-speech--session-seg-order session))
         (head (car queue)))
    (when head
      (setcar queue (cdr head))
      (unless (car queue)
        (setcdr queue nil))
      (setf (emacs-speech--session-seg-order-len session)
            (max 0 (1- (emacs-speech--session-seg-order-len session))))
      (car head))))

(defun emacs-speech-buffer--finalized-count (session)
  "Return the count of live `finalized' segments tracked by SESSION."
  (let ((segments (emacs-speech--session-segments session))
        (count 0))
    (when (hash-table-p segments)
      (maphash (lambda (_id seg)
                 (when (eq (emacs-speech--segment-state seg) 'finalized)
                   (setq count (1+ count))))
               segments))
    count))

(defun emacs-speech-buffer-live-seg-overlay-count (session)
  "Return the number of currently tracked segment records in SESSION."
  (let ((segments (and session (emacs-speech--session-segments session))))
    (if (hash-table-p segments)
        (hash-table-count segments)
      0)))

(defun emacs-speech-buffer--prune-seg-order (session)
  "Prune resolved or non-`finalized' head entries from SESSION's `seg-order'.
Compacts the queue if stale interior entries grow past 2x the live cap."
  (let ((cap-raw (emacs-speech--session-max-live-segments session)))
    (when cap-raw
      (let ((segments (emacs-speech--session-segments session))
            (queue (emacs-speech--session-seg-order session))
            (cap (max 1 cap-raw)))
        (when (and (hash-table-p segments) (consp queue))
          (while (and (car queue)
                      (let ((rec (gethash (caar queue) segments)))
                        (not (and rec (eq (emacs-speech--segment-state rec) 'finalized)))))
            (emacs-speech-buffer--order-pop session))
          (when (> (emacs-speech--session-seg-order-len session) (* 2 cap))
            (let ((new-head nil)
                  (new-tail nil)
                  (new-len 0)
                  (seen (make-hash-table :test 'equal)))
              (dolist (sid (car queue))
                (let ((rec (gethash sid segments)))
                  (when (and rec
                             (eq (emacs-speech--segment-state rec) 'finalized)
                             (not (gethash sid seen)))
                    (puthash sid t seen)
                    (let ((cell (list sid)))
                      (if new-tail
                          (setcdr new-tail cell)
                        (setq new-head cell))
                      (setq new-tail cell
                            new-len (1+ new-len))))))
              (setcar queue new-head)
              (setcdr queue new-tail)
              (setf (emacs-speech--session-seg-order-len session) new-len))))))))

(defun emacs-speech-buffer--evict-overflow-finalized (session)
  "Evict oldest `finalized' segment overlays in FIFO order until count <= cap.
Never touches `conflict' segments owned by `emacs-speech-merge'."
  (let ((cap-raw (emacs-speech--session-max-live-segments session)))
    (when cap-raw
      (let ((segments (emacs-speech--session-segments session))
            (cap (max 1 cap-raw)))
        (emacs-speech-buffer--prune-seg-order session)
        (let ((fin-count (emacs-speech-buffer--finalized-count session)))
          (while (> fin-count cap)
            (let ((oldest-id (emacs-speech-buffer--order-pop session)))
              (if oldest-id
                  (let ((rec (gethash oldest-id segments)))
                    (when (and rec (eq (emacs-speech--segment-state rec) 'finalized))
                      (let ((ov (emacs-speech--segment-overlay rec)))
                        (when (and ov (overlay-buffer ov))
                          (delete-overlay ov)))
                      (remhash oldest-id segments)
                      (setq fin-count (1- fin-count))))
                (let ((fallback-id nil)
                      (fallback-seq nil))
                  (maphash (lambda (sid seg)
                             (when (eq (emacs-speech--segment-state seg) 'finalized)
                               (let ((seq (emacs-speech-buffer--parse-seg-seq sid)))
                                 (when (or (null fallback-seq) (< seq fallback-seq))
                                   (setq fallback-id sid
                                         fallback-seq seq)))))
                           segments)
                  (if fallback-id
                      (let* ((rec (gethash fallback-id segments))
                             (ov (and rec (emacs-speech--segment-overlay rec))))
                        (when (and ov (overlay-buffer ov))
                          (delete-overlay ov))
                        (remhash fallback-id segments)
                        (setq fin-count (1- fin-count)))
                    (setq fin-count 0))))))
          (emacs-speech-buffer--prune-seg-order session))))))

;;; Target Validation & Session Lifecycle

(defun emacs-speech-buffer-validate-target (&optional buffer)
  "Validate that BUFFER (default current buffer) is writable and recordable.
Signals `user-error' for dead buffers, minibuffers, read-only buffers, or
buffers derived from `special-mode'."
  (let ((buf (or buffer (current-buffer))))
    (unless (buffer-live-p buf)
      (user-error "emacs-speech: 目标 buffer 已关闭，无法启动转写"))
    (when (minibufferp buf)
      (user-error "emacs-speech: 不能在 minibuffer 中启动转写"))
    (with-current-buffer buf
      (when buffer-read-only
        (user-error "emacs-speech: 目标 buffer 为只读状态，无法启动转写"))
      (when (derived-mode-p 'special-mode)
        (user-error "emacs-speech: 不能在只读特殊模式 (%s) 中启动转写" major-mode)))
    buf))

(defun emacs-speech-buffer--on-target-buffer-killed ()
  "Handle `kill-buffer-hook' when the locked target buffer is killed mid-session."
  (let ((sess emacs-speech-buffer--active-session))
    (when sess
      (setq emacs-speech-buffer--active-session nil)
      (let ((on-killed (emacs-speech--session-on-buffer-killed sess)))
        (emacs-speech-buffer-destroy-session sess t)
        (when on-killed
          (funcall on-killed))))))

(defun emacs-speech-buffer-create-session (session-id &rest args)
  "Create and lock a live transcription session on the target buffer.
Validates that the target buffer is not read-only, a minibuffer, or derived
from `special-mode'.  ARGS is a plist supporting:
  `:mode'                    `meeting' or `voice' (default `voice')
  `:target-buffer'           buffer to lock (defaults to `current-buffer')
  `:target-pos'              initial insertion position (defaults to `point')
  `:enable-context-snapshot' toggle context snapshot tracking (`meeting')
  `:enable-drop'             toggle watermark drop support (`voice')
  `:max-live-segments'       FIFO cap on finalized overlays (32 for `voice')
  `:on-status-change'        callback () invoked when status/anchor changes
  `:on-context-snapshot'     callback (entries-vec) for `meeting' context sync
  `:on-buffer-killed'        callback () invoked if target buffer is killed."
  (let* ((mode (or (plist-get args :mode) 'voice))
         (buf (emacs-speech-buffer-validate-target (plist-get args :target-buffer)))
         (raw-pos (plist-get args :target-pos))
         (enable-ctx (if (plist-member args :enable-context-snapshot)
                         (plist-get args :enable-context-snapshot)
                       (eq mode 'meeting)))
         (enable-drop (if (plist-member args :enable-drop)
                          (plist-get args :enable-drop)
                        (eq mode 'voice)))
         (max-live (if (plist-member args :max-live-segments)
                       (plist-get args :max-live-segments)
                     (when (eq mode 'voice)
                       emacs-speech-buffer--max-live-segments))))
    (with-current-buffer buf
      (let* ((pos (if (integerp raw-pos)
                      (save-restriction
                        (widen)
                        (max (point-min) (min (point-max) raw-pos)))
                    (point)))
             (mk (copy-marker pos t))
             ;; Preview overlay: strictly (nil, nil), NO evaporate, priority '(nil . 10).
             (prev-ov (make-overlay pos pos buf nil nil))
             (scratch (generate-new-buffer " *emacs-speech-replace-src*"))
             (hist (when enable-ctx
                     (emacs-speech-buffer--extract-pre-session-lines buf pos)))
             (sess (emacs-speech--make-session
                    :session-id session-id
                    :mode mode
                    :target-buffer buf
                    :insert-marker mk
                    :preview-overlay prev-ov
                    :scratch-buffer scratch
                    :last-finalized-seg-seq 0
                    :segments (make-hash-table :test 'equal)
                    :enable-context-snapshot enable-ctx
                    :enable-drop enable-drop
                    :max-live-segments max-live
                    :seg-order (cons nil nil)
                    :seg-order-len 0
                    :recent-history hist
                    :context-debounce-timer nil
                    :on-status-change (plist-get args :on-status-change)
                    :on-context-snapshot (plist-get args :on-context-snapshot)
                    :on-buffer-killed (plist-get args :on-buffer-killed))))
        (overlay-put prev-ov 'priority '(nil . 10))
        (with-current-buffer scratch
          (buffer-disable-undo))
        (setq emacs-speech-buffer--active-session sess)
        (add-hook 'kill-buffer-hook #'emacs-speech-buffer--on-target-buffer-killed nil t)
        sess))))

(defun emacs-speech-buffer-destroy-session (session &optional buffer-being-killed)
  "Clean up SESSION resources and sweep remaining `finalized' segments.
Preserves `conflict' segments owned by `emacs-speech-merge'."
  (when session
    (let ((timer (emacs-speech--session-context-debounce-timer session)))
      (when (timerp timer)
        (cancel-timer timer))
      (setf (emacs-speech--session-context-debounce-timer session) nil))
    (let ((buf (emacs-speech--session-target-buffer session))
          (prev-ov (emacs-speech--session-preview-overlay session))
          (mk (emacs-speech--session-insert-marker session))
          (scratch (emacs-speech--session-scratch-buffer session))
          (segments (emacs-speech--session-segments session)))
      (when (and (not buffer-being-killed) (buffer-live-p buf))
        (with-current-buffer buf
          (when (eq emacs-speech-buffer--active-session session)
            (setq emacs-speech-buffer--active-session nil))
          (remove-hook 'kill-buffer-hook
                       #'emacs-speech-buffer--on-target-buffer-killed t)))
      ;; Sweep all remaining `finalized' segments (never touch `conflict' segments).
      (when (hash-table-p segments)
        (maphash
         (lambda (_sid seg)
           (when (eq (emacs-speech--segment-state seg) 'finalized)
             (let ((ov (emacs-speech--segment-overlay seg)))
               (when (and ov (overlay-buffer ov))
                 (delete-overlay ov)))))
         segments)
        (clrhash segments))
      (setf (emacs-speech--session-seg-order session) (cons nil nil)
            (emacs-speech--session-seg-order-len session) 0)
      (when (and prev-ov (overlay-buffer prev-ov))
        (delete-overlay prev-ov))
      (when (markerp mk)
        (set-marker mk nil))
      (when (buffer-live-p scratch)
        (kill-buffer scratch))
      (emacs-speech-buffer--notify-status session))))

;;; Interim Preview Rendering (Zero-Undo, Visual Mirror Newlines)

(defun emacs-speech-buffer-handle-interim (session seg-id text)
  "Render volatile interim TEXT for SEG-ID in SESSION's preview overlay.
Zero buffer modification, zero undo entries, suppressed when
read-only or inside an Org folded subtree."
  (when session
    (let ((seg-seq (emacs-speech-buffer--parse-seg-seq seg-id)))
      (unless (<= seg-seq (emacs-speech--session-last-finalized-seg-seq session))
        (let ((buf (emacs-speech--session-target-buffer session))
              (mk (emacs-speech--session-insert-marker session))
              (preview-ov (emacs-speech--session-preview-overlay session)))
          (when (and (buffer-live-p buf) (marker-buffer mk))
            (with-current-buffer buf
              (let* ((pos (marker-position mk))
                     (folded-p (save-restriction
                                 (widen)
                                 (emacs-speech-buffer--org-pos-folded-p pos))))
                (if (or (string-empty-p text) buffer-read-only folded-p)
                    (overlay-put preview-ov 'after-string nil)
                  (let (display-str)
                    (save-excursion
                      (save-restriction
                        (widen)
                        (goto-char pos)
                        (let* ((need-lead (emacs-speech-buffer--need-leading-nl-p))
                               (need-trail (not (eolp)))
                               (line-beg (line-beginning-position))
                               (wpref (when (< line-beg (point-max))
                                        (get-text-property line-beg 'wrap-prefix)))
                               (lpref (when (< line-beg (point-max))
                                        (get-text-property line-beg 'line-prefix)))
                               (raw (concat (if need-lead "\n" "")
                                            text
                                            (if need-trail "\n" "")))
                               (props (list 'face 'emacs-speech-preview-face)))
                          (when wpref
                            (setq props (nconc (list 'wrap-prefix wpref) props)))
                          (when lpref
                            (setq props (nconc (list 'line-prefix lpref) props)))
                          (setq display-str (apply #'propertize raw props)))))
                    (move-overlay preview-ov pos pos buf)
                    (overlay-put preview-ov 'after-string display-str)))
                (emacs-speech-buffer--notify-status session)))
            (emacs-speech-buffer--maybe-redisplay-unfocused buf t)))))))

;;; Utterance Final Atomic Commit (Auto-Newline, Org Fold Safe, Paired Undo)

(defun emacs-speech-buffer-handle-final (session seg-id rev text will-correct)
  "Commit finalized utterance TEXT for SEG-ID (revision REV) into target buffer.
Enforces monotonic seg-seq deduplication, default auto-newline without ghost
blank lines, zero timestamps, unexpanded Org fold insertion, `will-correct'
gating with optional bounded FIFO eviction and context snapshot syncing,
paired `undo-boundary', and graceful read-only skipping."
  (when session
    (let ((seg-seq (emacs-speech-buffer--parse-seg-seq seg-id))
          (will-correct-p (emacs-speech-buffer--json-true-p will-correct)))
      (unless (<= seg-seq (emacs-speech--session-last-finalized-seg-seq session))
        (let ((buf (emacs-speech--session-target-buffer session))
              (mk (emacs-speech--session-insert-marker session))
              (preview-ov (emacs-speech--session-preview-overlay session))
              (segments (emacs-speech--session-segments session))
              (enable-ctx (emacs-speech--session-enable-context-snapshot session)))
          (when (and (buffer-live-p buf) (marker-buffer mk))
            (if (string-empty-p text)
                (with-current-buffer buf
                  (overlay-put preview-ov 'after-string nil)
                  (setf (emacs-speech--session-last-finalized-seg-seq session) seg-seq)
                  (emacs-speech-buffer--notify-status session))
              (let ((committed-ok nil)
                    (created-ov nil))
                (with-current-buffer buf
                  (let ((anchor (marker-position mk)))
                    (condition-case err
                        (let* ((following-wins
                                (cl-remove-if-not
                                 (lambda (w) (= (window-point w) anchor))
                                 (get-buffer-window-list buf 'no-minibuf t)))
                               (point-was-at-anchor (= (point) anchor))
                               text-beg text-end)
                          (overlay-put preview-ov 'after-string nil)
                          (save-excursion
                            (save-restriction
                              (widen)
                              (goto-char anchor)
                              (let* ((in-org (and (derived-mode-p 'org-mode)
                                                  (fboundp 'org-fold-folded-p)))
                                     (org-left-spec
                                      (and in-org (eq (char-after) ?\n)
                                           (org-fold-folded-p (point))
                                           (or (bobp) (not (org-fold-folded-p (1- (point)))))
                                           (org-fold-folded-p (point))))
                                     (org-right-spec
                                      (and in-org (not (org-fold-folded-p (point)))
                                           (> (point) (point-min))
                                           (org-fold-folded-p (1- (point)))))
                                     (org-interior-spec
                                      (and in-org (not org-left-spec) (not org-right-spec)
                                           (org-fold-folded-p (point))))
                                     (_ (when org-left-spec
                                          (forward-char 1)
                                          (set-marker mk (point))))
                                     (need-leading-nl
                                      (emacs-speech-buffer--need-leading-nl-p))
                                     (reuse-existing-nl
                                      (and (not org-right-spec) need-leading-nl
                                           (eolp) (eq (char-after) ?\n)))
                                     (ins-beg (point))
                                     (emacs-speech--internal-edit-p t))
                                (unwind-protect
                                    (progn
                                      (undo-boundary)
                                      (with-undo-amalgamate
                                        (when (or org-right-spec need-leading-nl)
                                          (insert "\n"))
                                        (setq text-beg (point))
                                        (insert text)
                                        (setq text-end (point))
                                        (unless (or org-right-spec reuse-existing-nl)
                                          (insert "\n")))
                                      (when org-right-spec
                                        (org-fold-region ins-beg text-end t org-right-spec))
                                      (when (and org-left-spec
                                                 (not (org-fold-folded-p text-beg)))
                                        (org-fold-region ins-beg (point) t org-left-spec))
                                      (when (and org-interior-spec
                                                 (not (org-fold-folded-p text-beg)))
                                        (org-fold-region ins-beg (point) t org-interior-spec))
                                      (when reuse-existing-nl
                                        (set-marker mk (1+ text-end))))
                                  (undo-boundary)))
                              (emacs-speech-buffer--realign-preview-overlay session)
                              (when will-correct-p
                                (let ((ov (make-overlay text-beg text-end buf t nil)))
                                  (overlay-put ov 'evaporate t)
                                  (overlay-put ov 'emacs-speech-segment-id seg-id)
                                  (when enable-ctx
                                    (overlay-put ov 'modification-hooks
                                                 (list #'emacs-speech-buffer--on-segment-modified)))
                                  (puthash seg-id
                                           (emacs-speech--make-segment
                                            :id seg-id :revision rev :overlay ov
                                            :snapshot-text text :state 'finalized)
                                           segments)
                                  (setq created-ov ov)
                                  (emacs-speech-buffer--order-push session seg-id)
                                  (emacs-speech-buffer--evict-overflow-finalized session)))))
                          (setf (emacs-speech--session-last-finalized-seg-seq session) seg-seq)
                          (let ((new-anchor (marker-position mk)))
                            (when (and point-was-at-anchor
                                       (<= (point-min) new-anchor (point-max)))
                              (goto-char new-anchor))
                            (dolist (w following-wins)
                              (when (and (window-live-p w)
                                         (<= (point-min) new-anchor (point-max)))
                                (set-window-point w new-anchor))))
                          (setq committed-ok t)
                          (emacs-speech-buffer--notify-status session))
                      ((buffer-read-only text-read-only)
                       (set-marker mk anchor)
                       (overlay-put preview-ov 'after-string nil)
                       (setf (emacs-speech--session-last-finalized-seg-seq session) seg-seq)
                       (emacs-speech-buffer--notify-status session)
                       (message "emacs-speech: 目标 buffer 或当前区域只读，已跳过本句写入 (%s)"
                                (error-message-string err))))))
                (when committed-ok
                  (when enable-ctx
                    (emacs-speech-buffer--record-history
                     session seg-id "asr" created-ov (string-trim text))
                    (emacs-speech-buffer--send-context-snapshot session))
                  (emacs-speech-buffer--maybe-redisplay-unfocused buf nil))))))))))

;;; Correction Writeback (Clean C Diff, Watermark `drop=true', Conflict Delegation)

(defun emacs-speech-buffer-handle-correction (session seg-id rev _base-text corrected-text changed &optional drop expect-llm-correction-p)
  "Apply asynchronous cloud/LLM correction for SEG-ID (revision REV) in SESSION.
When EXPECT-LLM-CORRECTION-P is non-nil, REV < 102, and DROP is nil,
stage-1 (`rev=101') updates `snapshot-text' and `revision' in place via Path A
while keeping `seg-ov' alive for `rev=102' cross-sentence LLM refinement.
When DROP is JSON-true (verified watermark hallucination or pure overlap tail):
- Unmodified segments are cleanly removed inside `save-restriction'+`widen'
  with paired `undo-boundary' + `with-undo-amalgamate', removing the trailing
  newline only when safe (at BOL and followed by `\\n', avoiding both blank
  lines and gluing neighboring lines), releasing `seg-ov' and realigning
  `preview-overlay'.
- Manually user-edited segments are NEVER deleted; their `seg-ov' is cleanly
  released with a non-intrusive notice.
Otherwise, unmodified segments are updated in place via C
`replace-region-contents' (Path A), and manually edited segments are
delegated to `emacs-speech-merge' (Path B)."
  (when session
    (let* ((buf (emacs-speech--session-target-buffer session))
           (segments (emacs-speech--session-segments session))
           (scratch-buf (emacs-speech--session-scratch-buffer session))
           (enable-ctx (emacs-speech--session-enable-context-snapshot session))
           (enable-drop (emacs-speech--session-enable-drop session))
           (changed-p (emacs-speech-buffer--json-true-p changed))
           (drop-p (and enable-drop (emacs-speech-buffer--json-true-p drop)))
           (expect-next-rev-p (and expect-llm-correction-p
                                   (< rev 102)
                                   (not drop-p))))
      (when (buffer-live-p buf)
        (let ((record (gethash seg-id segments)))
          (when record
            (let ((ov (emacs-speech--segment-overlay record))
                  (was-conflict (eq (emacs-speech--segment-state record) 'conflict)))
              (cond
               ;; Overlay already evaporated (e.g. user deleted the entire segment).
               ((not (and ov (overlay-buffer ov)))
                (when was-conflict
                  (emacs-speech-merge-cleanup-segment buf seg-id))
                (remhash seg-id segments)
                (emacs-speech-buffer--prune-seg-order session))
               ;; Monotonic revision check: drop stale correction.
               ((<= rev (emacs-speech--segment-revision record))
                nil)
               ;; Watermark hallucination / pure overlap tail removal (`drop=true').
               (drop-p
                (let* ((snapshot-text (emacs-speech--segment-snapshot-text record))
                       (current-text
                        (with-current-buffer buf
                          (save-restriction
                            (widen)
                            (buffer-substring-no-properties
                             (overlay-start ov) (overlay-end ov))))))
                  (when was-conflict
                    (emacs-speech-merge-cleanup-segment buf seg-id))
                  (if (equal current-text snapshot-text)
                      ;; Path A drop: unmodified segment -> delete cleanly without blank line
                      ;; or gluing adjacent lines.
                      (let ((deleted-ok nil))
                        (with-current-buffer buf
                          (condition-case err
                              (save-restriction
                                (widen)
                                (let* ((beg (overlay-start ov))
                                       (end (overlay-end ov))
                                       (at-bol (or (= beg (point-min))
                                                   (eq (char-before beg) ?\n)))
                                       (has-trail-nl (and (< end (point-max))
                                                          (eq (char-after end) ?\n)))
                                       (del-end (if (and at-bol has-trail-nl)
                                                    (1+ end)
                                                  end))
                                       (emacs-speech--internal-edit-p t))
                                  (unwind-protect
                                      (progn
                                        (undo-boundary)
                                        (with-undo-amalgamate
                                          (when (< beg del-end)
                                            (delete-region beg del-end)))
                                        (emacs-speech-buffer--realign-preview-overlay session)
                                        (setq deleted-ok t))
                                    (undo-boundary))))
                            ((buffer-read-only text-read-only)
                             (message "emacs-speech: 目标 buffer 或该段当前只读，已跳过水印幻觉清除 (%s)"
                                      (error-message-string err))))
                          (when (overlay-buffer ov)
                            (delete-overlay ov))
                          (remhash seg-id segments)
                          (emacs-speech-buffer--prune-seg-order session))
                        (when deleted-ok
                          (emacs-speech-buffer--notify-status session)
                          (emacs-speech-buffer--maybe-redisplay-unfocused buf nil)))
                    ;; User manually edited this segment: respect user text, never force delete.
                    (when (overlay-buffer ov)
                      (delete-overlay ov))
                    (remhash seg-id segments)
                    (emacs-speech-buffer--prune-seg-order session)
                    (message "emacs-speech: 段落 %s 已被手动修改，保留您的正文（已跳过自动清除）"
                             seg-id))))
               ;; Unchanged or blocked by guardrails: keep `seg-ov' if expecting `rev=102',
               ;; otherwise release segment overlay immediately.
               ((not changed-p)
                (if expect-next-rev-p
                    (setf (emacs-speech--segment-revision record) rev)
                  (let ((live-txt
                         (when enable-ctx
                           (with-current-buffer buf
                             (save-restriction
                               (widen)
                               (string-trim
                                (buffer-substring-no-properties
                                 (overlay-start ov) (overlay-end ov))))))))
                    (when was-conflict
                      (emacs-speech-merge-cleanup-segment buf seg-id))
                    (when (overlay-buffer ov)
                      (delete-overlay ov))
                    (when enable-ctx
                      (emacs-speech-buffer--detach-history-overlay session seg-id live-txt))
                    (remhash seg-id segments)
                    (emacs-speech-buffer--prune-seg-order session))))
               (t
                (let* ((snapshot-text (emacs-speech--segment-snapshot-text record))
                       (current-text
                        (with-current-buffer buf
                          (save-restriction
                            (widen)
                            (buffer-substring-no-properties
                             (overlay-start ov) (overlay-end ov))))))
                  (if (equal current-text snapshot-text)
                      ;; Path A: Unmodified segment -> minimal diff in-place update.
                      (progn
                        (when was-conflict
                          (emacs-speech-merge-cleanup-segment buf seg-id))
                        (with-current-buffer scratch-buf
                          (erase-buffer)
                          (insert corrected-text))
                        (let ((replaced-ok nil))
                          (with-current-buffer buf
                            (let (new-beg new-end pt-at-end pt-at-beg wins-at-end wins-at-beg)
                              (condition-case err
                                  (save-restriction
                                    (widen)
                                    (let* ((beg (overlay-start ov))
                                           (end (overlay-end ov))
                                           (was-folded (and (derived-mode-p 'org-mode)
                                                            (fboundp 'org-fold-folded-p)
                                                            (org-fold-folded-p beg)))
                                           (m-beg (copy-marker beg nil))
                                           (m-end (copy-marker end t))
                                           (emacs-speech--internal-edit-p t))
                                      (setq pt-at-end (= (point) end)
                                            pt-at-beg (= (point) beg)
                                            wins-at-end
                                            (cl-remove-if-not
                                             (lambda (w) (= (window-point w) end))
                                             (get-buffer-window-list buf 'no-minibuf t))
                                            wins-at-beg
                                            (cl-remove-if-not
                                             (lambda (w) (= (window-point w) beg))
                                             (get-buffer-window-list buf 'no-minibuf t)))
                                      (unwind-protect
                                          (progn
                                            (undo-boundary)
                                            (with-undo-amalgamate
                                              (combine-change-calls beg end
                                                (replace-region-contents
                                                 beg end scratch-buf 0.05 1024)))
                                            (setq new-beg (marker-position m-beg)
                                                  new-end (marker-position m-end))
                                            (when (and was-folded (< new-beg new-end))
                                              (org-fold-region new-beg new-end t was-folded))
                                            (when (and (overlay-buffer ov) (< new-beg new-end))
                                              (move-overlay ov new-beg new-end))
                                            (emacs-speech-buffer--realign-preview-overlay session)
                                            (setq replaced-ok t))
                                        (undo-boundary)
                                        (set-marker m-beg nil)
                                        (set-marker m-end nil))))
                                ((buffer-read-only text-read-only)
                                 (message "emacs-speech: 目标 buffer 或该段当前只读，已跳过自动纠正回写 (%s)"
                                          (error-message-string err))))
                              (when replaced-ok
                                (cond ((and pt-at-end (<= (point-min) new-end (point-max)))
                                       (goto-char new-end))
                                      ((and pt-at-beg (<= (point-min) new-beg (point-max)))
                                       (goto-char new-beg)))
                                (dolist (w wins-at-end)
                                  (when (and (window-live-p w)
                                             (<= (point-min) new-end (point-max)))
                                    (set-window-point w new-end)))
                                (dolist (w wins-at-beg)
                                  (when (and (window-live-p w)
                                             (<= (point-min) new-beg (point-max)))
                                    (set-window-point w new-beg))))
                              ;; Keep `seg-ov' alive across `rev=101' when expecting `rev=102';
                              ;; release immediately on final revision or read-only skip.
                              (if (and expect-next-rev-p replaced-ok (overlay-buffer ov))
                                  (progn
                                    (setf (emacs-speech--segment-revision record) rev
                                          (emacs-speech--segment-snapshot-text record) corrected-text
                                          (emacs-speech--segment-state record) 'finalized)
                                    (when was-conflict
                                      (emacs-speech-buffer--order-push session seg-id)))
                                (when (overlay-buffer ov)
                                  (delete-overlay ov))
                                (when enable-ctx
                                  (emacs-speech-buffer--detach-history-overlay session seg-id))
                                (remhash seg-id segments)
                                (emacs-speech-buffer--prune-seg-order session))))
                          (when replaced-ok
                            (when enable-ctx
                              (emacs-speech-buffer--record-history
                               session seg-id "corrected" nil (string-trim corrected-text))
                              (emacs-speech-buffer--send-context-snapshot session))
                            (emacs-speech-buffer--maybe-redisplay-unfocused buf nil))))
                    ;; Path B: User modified this segment -> delegate to `emacs-speech-merge'.
                    (setf (emacs-speech--segment-revision record) rev
                          (emacs-speech--segment-state record) 'conflict)
                    (emacs-speech-buffer--prune-seg-order session)
                    (with-current-buffer buf
                      (emacs-speech-merge-mount-conflict
                       ov seg-id rev snapshot-text current-text corrected-text
                       (lambda (sid)
                         (remhash sid segments)
                         (emacs-speech-buffer--prune-seg-order session)
                         (when (and enable-ctx (overlay-get ov 'emacs-speech-resolved))
                           (emacs-speech-buffer--detach-history-overlay
                            session sid (overlay-get ov 'emacs-speech-final-text))))))
                    (emacs-speech-buffer--maybe-redisplay-unfocused buf nil))))))))))))

(provide 'emacs-speech-buffer)
;;; emacs-speech-buffer.el ends here
