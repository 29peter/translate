import SwiftUI
import llama
import WhisperKit

@main
struct GreekCaptionsApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

final class SampleBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var data: [Float] = []
    func add(_ s: [Float]) { lock.lock(); data += s; lock.unlock() }
    // Returns a chunk after a pause (min 1.5 s) or at 8 s. 16 kHz audio.
    func take() -> [Float]? {
        lock.lock(); defer { lock.unlock() }
        guard data.count > 24_000 else { return nil }
        let tail = data.suffix(9_600)
        let quiet = tail.map { abs($0) }.reduce(0, +) / Float(tail.count) < 0.008
        guard quiet || data.count > 128_000 else { return nil }
        let out = data
        data = []
        let loud = out.contains { abs($0) > 0.03 }
        return loud ? out : nil
    }
}

@MainActor
final class Captioner: ObservableObject {
    @Published var lines: [String] = []
    @Published var status = "Loading model (first run needs internet)..."
    private var queue: [String] = []
    private var whisper: WhisperKit?
    private let buffer = SampleBuffer()

    func start() async {
        guard whisper == nil else { return }
        do {
            let pipe = try await WhisperKit(WhisperKitConfig(model: "large-v3-v20240930_626MB"))
            whisper = pipe
            guard await AudioProcessor.requestRecordPermission() else {
                status = "Allow the microphone in Settings"; return
            }
            let buf = buffer
            try pipe.audioProcessor.startRecordingLive(callback: { buf.add($0) })
            status = "Listening..."
            let options = DecodingOptions(task: .transcribe, language: "el",
                                          skipSpecialTokens: true, withoutTimestamps: true)
            while !Task.isCancelled {
                if let chunk = buffer.take() {
                    let results = try await pipe.transcribe(audioArray: chunk, decodeOptions: options)
                    let text = results.map(\.text).joined(separator: " ")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty { queue.append(text) }
                }
                try await Task.sleep(nanoseconds: 200_000_000)
            }
        } catch { status = "Error: \(error.localizedDescription)" }
    }

    func next() -> String? { queue.isEmpty ? nil : queue.removeFirst() }
    func show(_ s: String) { lines.append(s); if lines.count > 100 { lines.removeFirst() } }
}

actor Translator {
    private var ctx: OpaquePointer?
    private var model: OpaquePointer?
    private var vocab: OpaquePointer?

    func load() async throws {
        let name = "Hy-MT3-1.8B-Q4_K_M.gguf"
        let file = URL.documentsDirectory.appending(path: name)
        if !FileManager.default.fileExists(atPath: file.path) {
            let url = URL(string: "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/" + name)!
            let (tmp, response) = try await URLSession.shared.download(from: url)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
            try FileManager.default.moveItem(at: tmp, to: file)
        }
        llama_backend_init()
        model = llama_model_load_from_file(file.path, llama_model_default_params())
        guard model != nil else { throw URLError(.cannotDecodeContentData) }
        var p = llama_context_default_params()
        p.n_ctx = 1024
        p.n_batch = 1024
        ctx = llama_init_from_model(model, p)
        guard ctx != nil else { throw URLError(.cannotDecodeContentData) }
        vocab = llama_model_get_vocab(model)
    }

    private func prompt(_ text: String) -> String {
        guard let tmpl = llama_model_chat_template(model, nil) else { return text }
        let role = strdup("user"), content = strdup(text)
        defer { free(role); free(content) }
        var msg = llama_chat_message(role: role, content: content)
        var buf = [CChar](repeating: 0, count: 8192)
        let n = llama_chat_apply_template(tmpl, &msg, 1, true, &buf, Int32(buf.count))
        guard n > 0, n < Int32(buf.count) else { return text }
        return String(decoding: buf.prefix(Int(n)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    func translate(_ greek: String, to language: String) -> String {
        guard let ctx, let vocab else { return "" }
        let input = prompt("Translate the following segment into \(language), without additional explanation.\n\n\(greek)")
        var tokens = [llama_token](repeating: 0, count: 768)
        let count = llama_tokenize(vocab, input, Int32(input.utf8.count), &tokens, 768, true, true)
        guard count > 0 else { return "(text too long)" }
        tokens = Array(tokens.prefix(Int(count)))
        llama_memory_clear(llama_get_memory(ctx), true)
        let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
        defer { llama_sampler_free(sampler) }
        var bytes: [UInt8] = []
        for _ in 0..<200 {
            let status = tokens.withUnsafeMutableBufferPointer {
                llama_decode(ctx, llama_batch_get_one($0.baseAddress, Int32($0.count)))
            }
            guard status == 0 else { break }
            let next = llama_sampler_sample(sampler, ctx, -1)
            if llama_vocab_is_eog(vocab, next) { break }
            var piece = [CChar](repeating: 0, count: 256)
            let n = llama_token_to_piece(vocab, next, &piece, 256, 0, false)
            if n > 0 { bytes += piece.prefix(Int(n)).map { UInt8(bitPattern: $0) } }
            tokens = [next]
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

struct ContentView: View {
    @StateObject private var model = Captioner()
    @State private var target = "Arabic"
    @State private var ready = "Loading translator (first run downloads 1.4 GB)..."
    private let translator = Translator()

    var body: some View {
        VStack {
            Text(model.status)
            Text(ready)
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        ForEach(Array(model.lines.enumerated()), id: \.offset) { i, line in
                            Text(line).frame(maxWidth: .infinity, alignment: .leading).id(i)
                        }
                    }
                }
                .onChange(of: model.lines) { proxy.scrollTo(model.lines.count - 1) }
            }
            HStack {
                button("العربية", "Arabic")
                button("English", "English")
            }
        }
        .padding()
        .font(.custom("ArialMT", size: 12))
        .foregroundStyle(.green)
        .background(Color.black.ignoresSafeArea())
        .task {
            UIApplication.shared.isIdleTimerDisabled = true
            await model.start()
        }
        .task {
            do { try await translator.load() }
            catch { ready = "Translator error: \(error.localizedDescription)"; return }
            ready = "Translator ready"
            while !Task.isCancelled {
                if let greek = model.next() {
                    model.show(greek)
                    model.show(await translator.translate(greek, to: target))
                } else {
                    try? await Task.sleep(nanoseconds: 200_000_000)
                }
            }
        }
    }

    private func button(_ title: String, _ code: String) -> some View {
        Button(title) { target = code }
            .frame(maxWidth: .infinity)
            .padding(10)
            .border(target == code ? Color.green : Color.gray)
    }
}
